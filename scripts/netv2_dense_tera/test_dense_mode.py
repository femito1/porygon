#!/usr/bin/env python3
"""Tests for dense_mode.sh and build_env.py using temp NV2/LOCAL and mocked .pt files."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BUILD_ENV = HERE / "build_env.py"
BASE_ENV = HERE.parent / "netv2_p1tera" / "netv2.env.v23"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def make_ro_file(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(0o644)
    path.write_bytes(content)
    path.chmod(0o444)
    return sha256_bytes(content)


class FakeEnvFixture:
    """Self-contained temp NV2/LOCAL environment for densetera tests."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.nv2 = root / "nv2"
        self.local = root / "local"
        self.exp = self.nv2 / "council" / "dense-tera-20261206"
        self.runs_g9 = self.nv2 / "runs" / "g9"
        self.pool_src = self.exp / "common_pool"
        self.parent = self.exp / "parent" / "ckpt_03935015913.pt"
        self.prereg = self.exp / "PREREG.txt"
        self.cfg = self.exp / "CONFIG.env"
        self.py_bin = self.nv2 / "bin" / "py-densetera"
        self.built_env = root / "netv2.env"

        self.s0 = 3935015913
        self.setup_base_files()

    def setup_base_files(self) -> None:
        (self.local / "run").mkdir(parents=True, exist_ok=True)
        (self.local / "pool").mkdir(parents=True, exist_ok=True)
        self.runs_g9.mkdir(parents=True, exist_ok=True)
        (self.runs_g9 / "MODE").write_text("densetera\n", encoding="utf-8")

        # Needed by netv2.env.base when sourcing RUN_NAME=g9
        (self.nv2 / "runs" / "pretrain").mkdir(parents=True, exist_ok=True)
        (self.nv2 / "runs" / "pretrain" / "P1-g9h-dmg-s2.pt").write_text("p1", encoding="utf-8")
        (self.nv2 / "runs" / "pretrain" / "P3-g9-s2.pt").write_text("p3", encoding="utf-8")
        g9p4_dir = self.nv2 / "runs" / "g9p4"
        g9p4_dir.mkdir(parents=True, exist_ok=True)
        (g9p4_dir / "G9P4_STARTED").write_text("started\n", encoding="utf-8")
        p4_ckpt = self.nv2 / "runs" / "pretrain" / "P4.pt"
        p4_ckpt.write_text("p4", encoding="utf-8")
        (self.nv2 / "runs" / "g9p4-parked").mkdir(parents=True, exist_ok=True)

        # Executable mock python wrapper
        self.py_bin.parent.mkdir(parents=True, exist_ok=True)
        self.py_bin.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
        self.py_bin.chmod(0o755)
        succ_py = self.nv2 / "bin" / "py-src-24c633f"
        succ_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        succ_py.chmod(0o755)

        # Immutable parent, prereg, common pool
        self.parent_sha = make_ro_file(self.parent, b"mock-parent-pt\n")
        self.pre_sha = make_ro_file(self.prereg, b"dense-tera-prereg-v1\n")
        ps_input = self.exp / "simulator.js"
        digest = make_ro_file(ps_input, b"fixture simulator")
        self.ps_sha = make_ro_file(self.exp / "PS_BUILD.sha256", f"{digest}  {ps_input}\n".encode())

        self.pool_src.mkdir(parents=True, exist_ok=True)
        (self.pool_src / "frozen").mkdir(parents=True, exist_ok=True)
        make_ro_file(self.pool_src / "snap_001.pt", b"snap1\n")
        make_ro_file(self.pool_src / "snap_002.pt", b"snap2\n")
        make_ro_file(self.pool_src / "frozen" / "P3-g9-s2.pt", b"frozen-p3\n")
        manifest = json.dumps({"files": ["snap_001.pt", "snap_002.pt", "frozen/P3-g9-s2.pt"]}, sort_keys=True).encode()
        self.pool_sha = make_ro_file(self.pool_src / "manifest.json", manifest)
        make_ro_file(self.pool_src / "COMPLETE", b"ok\n")

        self.write_config_and_build()

    def write_config_and_build(self, overrides: dict[str, str] | None = None) -> None:
        cfg_vals = {
            "DTT_PARENT": str(self.parent),
            "DTT_PARENT_SHA": self.parent_sha,
            "DTT_S0": str(self.s0),
            "DTT_POOL": str(self.pool_src),
            "DTT_POOL_SHA": self.pool_sha,
            "DTT_PRE_SHA": self.pre_sha,
            "DTT_PY": str(self.py_bin),
            "DTT_PS_SHA": self.ps_sha,
        }
        if overrides:
            cfg_vals.update(overrides)
        cfg_text = "".join(f'{k}="{v}"\n' for k, v in cfg_vals.items())
        self.config_sha = make_ro_file(self.cfg, cfg_text.encode("utf-8"))
        self.build_env(self.config_sha)

    def build_env(self, config_sha: str) -> None:
        base_sha = sha256_file(BASE_ENV)
        subprocess.run(
            [
                sys.executable,
                str(BUILD_ENV),
                "--base",
                str(BASE_ENV),
                "--base-sha",
                base_sha,
                "--config-sha",
                config_sha,
                "--out",
                str(self.built_env),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def source_env(self, env_file: Path | None = None, local: Path | None = None, run_name: str = "g9", startup=False) -> dict[str, str]:
        target = env_file or self.built_env
        loc = str(local) if local is not None else ""
        if local is not None:
            local.mkdir(parents=True, exist_ok=True)
            # Real jobs have these liveness workers; fixtures must not spawn detached loops.
            for lineage in ("DTE", "DTC", "DTEcd", "DTCcd", "G9P4"):
                (local / f".toucher-{lineage}").touch()
        script = f"""
set -euo pipefail
export NV2={self.nv2!s}
export RUN_NAME={run_name}
export NV2_GPU_MIB=46068
export SLURM_JOB_ID={"999001" if local is not None else ""}
{"export LOCAL=" + loc if loc else "unset LOCAL"}
{"unset CORES; . " + str(target) if startup else ""}
export CORES=10
. {target!s}
printf 'G9_MODE=%s\\n' "${{G9_MODE:-}}"
printf 'PY=%s\\n' "${{PY:-}}"
printf 'TOTAL=%s\\n' "${{TOTAL:-}}"
printf 'FORMAT=%s\\n' "${{FORMAT:-}}"
printf 'ANCHOR=%s\\n' "${{ANCHOR:-}}"
printf 'PORYGON_PS=%s\\n' "${{PORYGON_PS:-}}"
printf 'NV2_DTT_ARM=%s\\n' "${{NV2_DTT_ARM:-}}"
printf 'NV2_DTT_STAGE=%s\\n' "${{NV2_DTT_STAGE:-}}"
printf 'NV2_DTT_L=%s\\n' "${{NV2_DTT_L:-}}"
printf 'TRAIN_ARGS=%s\\n' "${{TRAIN_ARGS:-}}"
"""
        with tempfile.TemporaryFile(mode="w+") as output:
            proc = subprocess.Popen(["bash", "-c", script], stdout=output, stderr=subprocess.STDOUT,
                                    text=True, start_new_session=True)
            try:
                proc.wait(timeout=15)
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            output.seek(0)
            res = subprocess.CompletedProcess(proc.args, proc.returncode, output.read(), "")
        if res.returncode != 0:
            raise AssertionError(f"bash exited {res.returncode}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        out: dict[str, str] = {}
        for line in res.stdout.splitlines():
            k, _, v = line.partition("=")
            out[k] = v
        return out


def write_ckpt(base_dir: Path, lin: str, step: int, mtime: float | None = None) -> Path:
    ckpt = base_dir / lin / "checkpoints" / f"ckpt_{step:011d}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(f"ckpt {step}\n", encoding="utf-8")
    if mtime is not None:
        os.utime(ckpt, (mtime, mtime))
    return ckpt


def write_final(base_dir: Path, lin: str, step: int, mtime: float | None = None) -> Path:
    # A completed 100M-step phase represents hours, beyond the crash-loop window.
    launches = base_dir.parent / ".dtt-launches"
    if launches.exists():
        launches.write_text(f"{int(time.time()) - 3600}\n")
    ldir = base_dir / lin
    ldir.mkdir(parents=True, exist_ok=True)
    fin = ldir / "final_model.pt"
    (ldir / "PROCESS_STATUS.json").write_text(json.dumps(dict(status="OK", counters=dict(steps=step))))
    fin.write_text(f"final {step}\n", encoding="utf-8")
    (ldir / "train.log").write_text(f"saved final_model.pt at {step:,} steps\n", encoding="utf-8")
    if mtime is not None:
        os.utime(fin, (mtime, mtime))
    return fin


def test_build_env_validation_and_old_modes_byte_equivalent(tmp_path: Path) -> None:
    fx = FakeEnvFixture(tmp_path)
    base_sha = sha256_file(BASE_ENV)

    # Wrong base sha fails
    bad = subprocess.run(
        [sys.executable, str(BUILD_ENV), "--base", str(BASE_ENV), "--base-sha", "0" * 64, "--config-sha", fx.config_sha, "--out", str(tmp_path / "x.env")],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0

    # @CONFIG_SHA@ substituted literally
    built_text = fx.built_env.read_text(encoding="utf-8")
    assert "@CONFIG_SHA@" not in built_text
    assert f'NV2_DTT_CONFIG_SHA="{fx.config_sha}"' in built_text

    # Old modes produce byte-equivalent args
    for mode in ("g9p4", "p1tera", "g9q", "g9q2", "g9qbf", "g9qent", "g9r", "g9e", "g9s"):
        before = FakeEnvFixture(tmp_path / f"before-{mode}")
        after = FakeEnvFixture(tmp_path / f"after-{mode}")
        (before.runs_g9 / "MODE").write_text(f"{mode}\n", encoding="utf-8")
        (after.runs_g9 / "MODE").write_text(f"{mode}\n", encoding="utf-8")
        orig = before.source_env(env_file=BASE_ENV, local=None, run_name="g9")
        new = after.source_env(local=None, run_name="g9")
        for key in ("G9_MODE", "PY", "TOTAL", "FORMAT", "ANCHOR", "PORYGON_PS", "TRAIN_ARGS"):
            assert new[key].replace(str(after.nv2), "NV2") == orig[key].replace(str(before.nv2), "NV2"), f"mode {mode} key {key} differed"

    for run_name in ("r1", "g4r1bf"):
        orig = fx.source_env(env_file=BASE_ENV, local=None, run_name=run_name)
        new = fx.source_env(env_file=fx.built_env, local=None, run_name=run_name)
        for key in ("PY", "TOTAL", "FORMAT", "ANCHOR", "PORYGON_PS", "TRAIN_ARGS"):
            assert new[key] == orig[key], f"run {run_name} key {key} differed"


@pytest.mark.parametrize("bad_case", ["writable_prereg", "bad_prereg_sha", "writable_parent", "bad_parent_sha", "placeholder_cfg", "bad_pool_manifest", "writable_cfg"])
def test_wrong_prereg_parent_config_auto_p4(tmp_path: Path, bad_case: str) -> None:
    fx = FakeEnvFixture(tmp_path)
    if bad_case == "writable_prereg":
        fx.prereg.chmod(0o644)
    elif bad_case == "bad_prereg_sha":
        make_ro_file(fx.prereg, b"tampered-prereg\n")
    elif bad_case == "writable_parent":
        fx.parent.chmod(0o644)
    elif bad_case == "bad_parent_sha":
        make_ro_file(fx.parent, b"tampered-parent\n")
    elif bad_case == "placeholder_cfg":
        fx.write_config_and_build({"DTT_PY": "/tmp/TBD/py"})
    elif bad_case == "bad_pool_manifest":
        make_ro_file(fx.pool_src / "manifest.json", b'{"tampered": true}')
    elif bad_case == "writable_cfg":
        fx.cfg.chmod(0o644)

    res = fx.source_env(local=fx.local)
    assert res["G9_MODE"] == "g9p4"
    assert (fx.runs_g9 / "MODE").read_text(encoding="utf-8").strip() == "g9p4"
    assert (fx.runs_g9 / "MODE.densetera").read_text(encoding="utf-8").strip() == "densetera"
    assert (fx.exp / "FAILED").is_file()
    assert (fx.runs_g9 / "restart").is_file()


def test_c_flag_off_e_flag_on_and_full_lifecycle(tmp_path: Path) -> None:
    fx = FakeEnvFixture(tmp_path)

    # 1. Arm E train first start
    res = fx.source_env(local=fx.local)
    assert res["G9_MODE"] == "densetera"
    assert res["NV2_DTT_ARM"] == "E"
    assert res["NV2_DTT_STAGE"] == "train"
    assert res["NV2_DTT_L"] == "DTE"
    assert res["TOTAL"] == str(fx.s0 + 100_000_000)
    assert res["PORYGON_PS"] == "/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11"
    assert "--dense-tera-targets" in res["TRAIN_ARGS"]
    assert "--seed 82636061" in res["TRAIN_ARGS"]
    assert f"--kl-monitor {fx.parent} --kl-monitor-until {fx.s0 + 2_000_000}" in res["TRAIN_ARGS"]
    assert f"--pool-dir {fx.exp / 'pools' / 'DTE'}" in res["TRAIN_ARGS"]
    assert f"--resume {fx.parent}" in res["TRAIN_ARGS"]
    assert (fx.exp / "pools" / "DTE" / "READY").is_file()

    # 2. Resume seed derives from the checkpoint, independently of source-call count.
    now = time.time()
    older_step = write_ckpt(fx.local / "run", "DTE", fx.s0 + 10_000_000, mtime=now + 100)
    higher_step = write_ckpt(fx.local / "run", "DTE", fx.s0 + 25_000_000, mtime=now - 100)
    res2 = fx.source_env(local=fx.local)
    assert f"--seed {82636061 + 25_000_000}" in res2["TRAIN_ARGS"]
    assert f"--resume {higher_step}" in res2["TRAIN_ARGS"]
    assert str(older_step) not in res2["TRAIN_ARGS"]

    # 3. Arm E reaches S0 + 100M -> branch published -> Arm E cooldown starts
    write_final(fx.local / "run", "DTE", fx.s0 + 100_000_000)
    res3 = fx.source_env(local=fx.local)
    assert res3["NV2_DTT_ARM"] == "E"
    assert res3["NV2_DTT_STAGE"] == "cooldown"
    assert res3["NV2_DTT_L"] == "DTEcd"
    assert res3["TOTAL"] == str(fx.s0 + 105_000_000)
    assert "--dense-tera-targets" in res3["TRAIN_ARGS"]
    assert "--seed 82636062" in res3["TRAIN_ARGS"]
    assert f"--cooldown-start {fx.s0 + 100_000_000} --final-lr-frac 0.1 --guard-entropy-min 0.35" in res3["TRAIN_ARGS"]
    assert (fx.exp / "E" / "BRANCH").is_file()
    assert (fx.exp / "pools" / "DTEcd" / "READY").is_file()

    # 4. Arm E cooldown finishes -> Arm C train starts (C flag OFF)
    write_final(fx.local / "run", "DTEcd", fx.s0 + 105_000_000)
    res4 = fx.source_env(local=fx.local)
    assert res4["NV2_DTT_ARM"] == "C"
    assert res4["NV2_DTT_STAGE"] == "train"
    assert res4["NV2_DTT_L"] == "DTC"
    assert "--dense-tera-targets" not in res4["TRAIN_ARGS"]
    assert "--seed 82636061" in res4["TRAIN_ARGS"]
    assert (fx.exp / "E" / "FINAL").is_file()

    # 5. Arm C reaches cap -> Arm C cooldown starts (C flag OFF)
    write_final(fx.local / "run", "DTC", fx.s0 + 100_000_000)
    res5 = fx.source_env(local=fx.local)
    assert res5["NV2_DTT_ARM"] == "C"
    assert res5["NV2_DTT_STAGE"] == "cooldown"
    assert res5["NV2_DTT_L"] == "DTCcd"
    assert "--dense-tera-targets" not in res5["TRAIN_ARGS"]
    assert "--seed 82636062" in res5["TRAIN_ARGS"]

    # 6. Arm C cooldown finishes -> ARMS_DONE + auto-return to g9p4 in same pass
    write_final(fx.local / "run", "DTCcd", fx.s0 + 105_000_000)
    res6 = fx.source_env(local=fx.local)
    assert res6["G9_MODE"] == "g9p4"
    assert (fx.exp / "ARMS_DONE").is_file()
    assert not os.access(fx.exp / "ARMS_DONE", os.W_OK)
    assert (fx.runs_g9 / "MODE").read_text(encoding="utf-8").strip() == "g9p4"
    assert (fx.runs_g9 / "MODE.densetera").read_text(encoding="utf-8").strip() == "densetera"
    assert (fx.runs_g9 / "restart").is_file()


def test_terminal_failure_guard_trip_and_launch_loop(tmp_path: Path) -> None:
    # Guard trip preserves evidence and auto-returns to g9p4; DEADLINE suppresses restart
    fx = FakeEnvFixture(tmp_path / "case1")
    (fx.local / "run" / "DTE").mkdir(parents=True, exist_ok=True)
    (fx.local / "run" / "DTE" / "GUARD_TRIPPED").write_text("entropy below 0.5\n", encoding="utf-8")
    (fx.local / "DEADLINE").write_text("1\n", encoding="utf-8")

    res = fx.source_env(local=fx.local)
    assert res["G9_MODE"] == "g9p4"
    assert (fx.exp / "TRIPPED").is_file()
    assert (fx.exp / "FAILED").is_file()
    assert any((fx.local / "run" / "DTE").glob("GUARD_TRIPPED.dtt-*"))
    assert not (fx.runs_g9 / "restart").exists()

    # After four launches the next source returns to P4 and keeps its restart armed.
    fx2 = FakeEnvFixture(tmp_path / "case2")
    for i in range(4):
        if (fx2.runs_g9 / "restart").exists():
            (fx2.runs_g9 / "restart").unlink()
        fx2.source_env(local=fx2.local)
    res_next = fx2.source_env(local=fx2.local)
    assert (fx2.exp / "FAILED").is_file()
    assert res_next["G9_MODE"] == "g9p4"
    assert (fx2.runs_g9 / "restart").exists()


def test_double_source_at_fresh_start_keeps_initial_seed_and_one_attempt(tmp_path):
    fx = FakeEnvFixture(tmp_path)
    result = fx.source_env(local=fx.local, startup=True)
    assert "--seed 82636061" in result["TRAIN_ARGS"]
    assert len((fx.local / ".dtt-launches").read_text().splitlines()) == 1


def test_evaluation_release_is_once_for_the_pinned_job(tmp_path):
    script = f'''
set -euo pipefail
source {HERE / "dense_mode.sh"}
NV2_DTT={tmp_path}
DTT_EVAL_JOB=123456
scontrol() {{ [ "$*" = "release 123456" ]; echo released >> "$NV2_DTT/calls"; }}
nv2_dtt_release_eval
nv2_dtt_release_eval
'''
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == ["released"]
    assert (tmp_path / "EVAL_RELEASED").read_text().strip() == "123456"


def test_normal_frozen_best_rotation_survives_restart(tmp_path):
    fx = FakeEnvFixture(tmp_path)
    old = fx.pool_src / "frozen" / "best-03900000000.pt"
    make_ro_file(old, b"old best")
    fx.source_env(local=fx.local)
    frozen = fx.exp / "pools" / "DTE" / "frozen"
    (frozen / old.name).unlink()
    (frozen / "best-03940000000.pt").write_bytes(b"new learned best")
    result = fx.source_env(local=fx.local)
    assert result["G9_MODE"] == "densetera" and not (fx.exp / "FAILED").exists()
    assert (frozen / "best-03940000000.pt").exists()


@pytest.mark.parametrize("kind", ["guard", "failed_process"])
def test_mirrored_failure_is_seen_on_a_new_node(tmp_path, kind):
    fx = FakeEnvFixture(tmp_path)
    fx.source_env(local=fx.local)
    mirror = fx.nv2 / "runs" / "g9" / "999000" / "DTE"
    mirror.mkdir(parents=True)
    if kind == "guard":
        (mirror / "GUARD_TRIPPED").write_text("collapse\n")
    else:
        (mirror / "PROCESS_STATUS.json").write_text(json.dumps(dict(status="FAILED")))
    result = fx.source_env(local=tmp_path / "fresh-node")
    assert result["G9_MODE"] == "g9p4" and (fx.exp / "FAILED").exists()


@pytest.mark.parametrize("kind", ["missing", "failed", "wrong_counter"])
def test_cap_final_requires_a_confirmed_successful_process(tmp_path, kind):
    fx = FakeEnvFixture(tmp_path)
    fx.source_env(local=fx.local)
    final = write_final(fx.local / "run", "DTE", fx.s0 + 100_000_000)
    status = final.parent / "PROCESS_STATUS.json"
    if kind == "missing":
        status.unlink()
    else:
        status.write_text(json.dumps(dict(status="FAILED" if kind == "failed" else "OK",
            counters=dict(steps=fx.s0 + 99_000_000))))
    result = fx.source_env(local=fx.local)
    assert result["G9_MODE"] == "g9p4" and not (fx.exp / "E" / "BRANCH").exists()


def test_fresh_local_resume_retains_persistent_pool_and_inode_checks(tmp_path: Path) -> None:
    fx = FakeEnvFixture(tmp_path)
    # Initial launch initializes persistent NFS pool
    fx.source_env(local=fx.local)
    dte_pool = fx.exp / "pools" / "DTE"
    custom_snap = dte_pool / "dte_snap_001.pt"
    custom_snap.write_text("arm-snapshot\n", encoding="utf-8")

    # Mirror checkpoint to NV2, then simulate node change with completely fresh LOCAL
    write_ckpt(fx.nv2 / "runs" / "g9" / "999000", "DTE", fx.s0 + 15_000_000)
    fresh_local = tmp_path / "fresh_local"
    (fresh_local / "run").mkdir(parents=True, exist_ok=True)
    res = fx.source_env(local=fresh_local)
    assert res["G9_MODE"] == "densetera"
    assert (dte_pool / "READY").is_file()
    assert custom_snap.is_file()
    assert "ckpt_03950015913.pt" in res["TRAIN_ARGS"]
    # Source pool files remain read-only
    assert not os.access(fx.pool_src / "snap_001.pt", os.W_OK)

    # Partial pool before READY: same inode accepted, different inode rejected without deletion
    fx2 = FakeEnvFixture(tmp_path / "partial")
    fx2.source_env(local=fx2.local)
    dtc_pool = fx2.exp / "pools" / "DTC"
    dtc_pool.mkdir(parents=True, exist_ok=True)
    os.link(fx2.pool_src / "snap_001.pt", dtc_pool / "snap_001.pt")
    # Put E in DONE so C runs
    write_final(fx2.local / "run", "DTE", fx2.s0 + 100_000_000)
    fx2.source_env(local=fx2.local)
    write_final(fx2.local / "run", "DTEcd", fx2.s0 + 105_000_000)
    res_ok = fx2.source_env(local=fx2.local)
    assert res_ok["NV2_DTT_ARM"] == "C"
    assert (dtc_pool / "READY").is_file()

    # Different inode before READY -> fail closed, file NOT deleted
    fx3 = FakeEnvFixture(tmp_path / "bad_inode")
    dte_pool3 = fx3.exp / "pools" / "DTE"
    dte_pool3.mkdir(parents=True, exist_ok=True)
    rogue = dte_pool3 / "snap_001.pt"
    rogue.write_text("wrong-inode\n", encoding="utf-8")
    res_bad = fx3.source_env(local=fx3.local)
    assert res_bad["G9_MODE"] == "g9p4"
    assert rogue.is_file()
    assert not (dte_pool3 / "READY").exists()


@pytest.mark.parametrize("mutation", ["missing_ready", "missing_base_file", "wrong_ready"])
def test_started_pool_damage_never_rebuilds_base_or_deletes_evidence(tmp_path, mutation):
    fx = FakeEnvFixture(tmp_path)
    fx.source_env(local=fx.local)
    pool = fx.exp / "pools" / "DTE"
    extra = pool / "learned.pt"
    extra.write_bytes(b"retain this learned opponent")
    write_ckpt(fx.nv2 / "runs" / "g9" / "999000", "DTE", fx.s0 + 15_000_000)
    if mutation == "missing_ready":
        (pool / "READY").unlink()
    elif mutation == "missing_base_file":
        (pool / "snap_001.pt").unlink()
    else:
        (pool / "READY").write_text("wrong provenance\n")
    result = fx.source_env(local=tmp_path / "new-node")
    assert result["G9_MODE"] == "g9p4" and (fx.exp / "FAILED").exists()
    assert extra.read_bytes() == b"retain this learned opponent"
    if mutation == "missing_base_file":
        assert not (pool / "snap_001.pt").exists()


@pytest.mark.parametrize("corrupt_kind", ["missing_file", "writable_file", "bad_hash"])
def test_existing_corrupt_final_fails_closed(tmp_path: Path, corrupt_kind: str) -> None:
    fx = FakeEnvFixture(tmp_path)
    e_final_dir = fx.exp / "E" / "final"
    e_final_dir.mkdir(parents=True, exist_ok=True)
    fin_pt = e_final_dir / f"{fx.s0 + 105_000_000:011d}.pt"
    sha = make_ro_file(fin_pt, b"final-e\n")
    (fx.exp / "E" / "FINAL").write_text(f"{fin_pt} {fx.s0 + 105_000_000} {sha}\n", encoding="utf-8")

    if corrupt_kind == "missing_file":
        fin_pt.chmod(0o644)
        fin_pt.unlink()
    elif corrupt_kind == "writable_file":
        fin_pt.chmod(0o644)
    elif corrupt_kind == "bad_hash":
        make_ro_file(fin_pt, b"corrupted-final-e\n")

    res = fx.source_env(local=fx.local)
    assert res["G9_MODE"] == "g9p4"
    assert (fx.exp / "FAILED").is_file()
    assert (fx.runs_g9 / "MODE").read_text(encoding="utf-8").strip() == "g9p4"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
