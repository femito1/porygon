"""Exercise the deployment gate with fake Slurm; never signal a real process."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
BASE_SHA = "1bad0410ca6a5ce59a71208d6da2eaabe436c1ad8a9235642678a4edbeb59282"
PARENT_SHA = "ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("failure", [None, "pool_failed", "changed_master"])
def test_only_a_complete_reviewed_trial_can_request_restart(tmp_path, failure):
    cluster = tmp_path / "cluster"
    d = cluster / "council" / "dense-tera-20261206"
    code = d / "code" / "scripts" / "netv2_dense_tera"
    code.mkdir(parents=True)
    (d / "setup").mkdir()
    (d / "common-pool").mkdir()
    (d / "parent").mkdir()
    (d / "setup" / "RESULT.txt").write_text("ARCHIVE-READY\n")
    (d / "common-pool" / "COMPLETE").write_text("COMPLETE\n")
    (d / "common-pool" / "manifest.json").write_text(json.dumps(dict(
        status="FROZEN-COMPLETE", file_count=1303, files=[dict(path=f"{i}.pt") for i in range(1303)])))
    parent = d / "parent" / "ckpt_03935015913.pt"
    parent.write_bytes(b"fixture parent")
    for name in ("build_env.py", "dense_mode.sh", "evaluate.sbatch"):
        shutil.copyfile(HERE / name, code / name)
    base = HERE.parent / "netv2_p1tera" / "netv2.env.v23"
    shutil.copyfile(base, cluster / "netv2.env")
    shutil.copyfile(base, d / "netv2.env.base")
    (d / "PREREG.txt").write_text("frozen fixture protocol\n")
    (d / "PREREG.txt").chmod(0o444)
    (d / "py").write_text("#!/bin/sh\nexit 0\n")
    (d / "py").chmod(0o555)
    paths = list(code.iterdir())
    (d / "CODE.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(d)}\n" for p in paths))
    (d / "REVIEWED.sha256").write_text(f"{sha(d/'CODE.sha256')}  CODE.sha256\n")
    (d / "PS_BUILD.sha256").write_text(f"{sha(d/'PREREG.txt')}  {d/'PREREG.txt'}\n")
    g9 = cluster / "runs" / "g9"
    g9.mkdir(parents=True)
    (g9 / "MODE").write_text("g9p4\n")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    stubs = dict(squeue="#!/bin/sh\necho 123456\n",
                 sbatch="#!/bin/sh\necho 987654\n",
                 srun='#!/bin/sh\nprintf \'{"pid":111,"action":"fixture"}\\n\'\n')
    for name, body in stubs.items():
        p = bindir / name; p.write_text(body); p.chmod(0o755)
    script = (HERE / "arm_trial.sh").read_text().replace(
        "C=/vol/bitbucket/fr1226/porygon-ws-netv2", f"C={cluster}").replace(
        "PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python", f"PY={sys.executable}").replace(
        BASE_SHA, sha(base)).replace(PARENT_SHA, sha(parent))
    runner = tmp_path / "arm.sh"
    runner.write_text(script)
    original = (cluster / "netv2.env").read_bytes()
    if failure == "pool_failed":
        (d / "common-pool" / "FAILED").write_text("incomplete archive\n")
    elif failure == "changed_master":
        (cluster / "netv2.env").write_bytes(original + b"# someone changed the live configuration\n")
        original = (cluster / "netv2.env").read_bytes()
    env = dict(os.environ, SLURM_JOB_ID="111111", PATH=str(bindir)+":"+os.environ["PATH"])
    result = subprocess.run(["bash", str(runner)], env=env, capture_output=True, text=True, timeout=20)
    if failure:
        assert result.returncode != 0
        assert (cluster / "netv2.env").read_bytes() == original
        assert (g9 / "MODE").read_text().strip() == "g9p4"
        assert not (d / "LAUNCH_ATTEMPTED").exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert (d / "netv2.env.before").read_bytes() == original
        assert (g9 / "MODE").read_text().strip() == "densetera"
        assert (g9 / "restart").exists()
        assert "RESTART_REQUESTED" in (d / "LAUNCH_STATUS").read_text()
        assert "DTT_EVAL_JOB=987654" in (d / "CONFIG.env").read_text()
