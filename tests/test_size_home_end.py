"""scripts/netv2_size/home_end.sh with a made-up trainer: it takes over only when "full" has all its steps and its trainer has ended, keeps the pool that train.sh would have removed, and leaves what final.sh reads.
Not beside a second run of this file: the script ends every "train4.sh small" of this user, as it should."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]
S0, T = 5685054256, 5685054256 + 300000000
MOCK = f"""#!{sys.executable}
import sys, time
import torch
a = sys.argv[1:]
if a[0] == "-c":
    sys.argv = a[1:]
    exec(a[1])
    sys.exit()
v = lambda k: a[len(a) - 1 - a[::-1].index(k) + 1]
print("ARGS", " ".join(a), flush=True)
if (n := open("{{fails}}").read().strip()) and int(n) > 0:
    open("{{fails}}", "w").write(str(int(n) - 1)); sys.exit(1)
torch.save({{{{"counters": {{{{"steps": int(v("--total-steps")) + 7}}}}}}}}, v("--run-dir") + "/final_model.pt")
"""


def state(path, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"counters": {"steps": steps}}, path)


@pytest.fixture
def world(tmp_path):
    d, tmp = tmp_path / "b/council/size-20261224", tmp_path / "tmp"
    for x in ("small", "big"):
        for s in ("warm", "half", "rate-7e-05"):
            (d / x / s / "pool").mkdir(parents=True)
    for k in range(3):
        (d / f"small/half/pool/0568000000{k}.pt").touch()
    for f, v in (("RATE", "3.5e-05"), ("STEPS", "0.54"), ("FULL", "5840088255"), ("COOL", "2553585")):
        (d / f).write_text(v)
    near, here = tmp / "ws-size-9-small", tmp / "ws-size-run-9-small"
    (near / "frozen").mkdir(parents=True)
    for n in ("05680000000", "05680000001", "05680000002", "05984000000", f"{T + 900:011d}"):
        (near / f"{n}.pt").touch()
    (here / "full/run/checkpoints").mkdir(parents=True)
    (here / "full/stdout.log").write_text("the log of full\n")
    fails = tmp_path / "fails"
    fails.write_text("0")
    py = tmp_path / "python"
    py.write_text(MOCK.format(fails=fails))
    py.chmod(0o755)
    e = tmp_path / "e"
    (e / "big").mkdir(parents=True)
    (e / "big/DONE").touch()
    env = {**os.environ, "SLURM_JOB_ID": "9", "SLURM_JOB_END_TIME": str(int(time.time()) + 90000), "SE_B": str(tmp_path / "b"), "SE_E": str(e), "SE_TMP": str(tmp), "SE_WAIT": "1", "SE_PY": str(py)}
    return d, e, near, here, fails, env


def start(env):
    return subprocess.Popen(["bash", ROOT / "scripts/netv2_size/home_end.sh", "small"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_takes_over_at_the_end_and_not_before(world, tmp_path):
    d, e, near, here, fails, env = world
    fake = tmp_path / "netv2_size/train4.sh"
    fake.parent.mkdir()
    fake.write_text(f"trap 'rm -rf {near}' EXIT\nwhile :; do sleep 1; done\n")
    old = subprocess.Popen(["bash", str(fake), "small"])
    state(here / "full/run/checkpoints/ckpt_05980000000.pt", 5980000000)
    p = start(env)
    time.sleep(4)
    assert p.poll() is None and old.poll() is None and not (e / "small/full/final.pt").exists()
    fails.write_text("1")  # the cooldown's first start fails
    state(here / "full/run/final_model.pt", T + 5)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    assert old.wait(5) == -9 and near.exists() and not (near / f"{T + 900:011d}.pt").exists() and (near / "05984000000.pt").exists()
    steps = {s: torch.load(e / f"small/{s}/final.pt")["counters"]["steps"] for s in ("full", "cd")}
    assert steps == {"full": T + 5, "cd": T + 5 + 5000000 + 7} and (e / "small/DONE").exists()
    args = [x for x in (e / "small/cd/stdout.log").read_text().splitlines() if x.startswith("ARGS")]
    assert len(args) == 2 and "--seed 9122801 " in args[0] and "--seed 9122802 " in args[1]
    assert args[1].endswith(f"--lr 7e-05 --cooldown-start {T + 5} --final-lr-frac 0.1 --guard-entropy-min 0.35") and f"--total-steps {T + 5 + 5000000} " in args[1]
    view = e / "view/small"
    assert (view / "full/stdout.log").read_text() == "the log of full\n" and (view / "half").resolve() == d / "small/half" and (e / "view/RATE").read_text() == "3.5e-05"


def test_a_pool_that_is_not_whole_or_a_tripped_guard_stops_it(world):
    d, e, near, here, fails, env = world
    state(here / "full/run/final_model.pt", T)
    for n in ("05680000000", "05680000001", "05984000000", f"{T + 900:011d}"):
        (near / f"{n}.pt").unlink()
    out, _ = start(env).communicate(timeout=60)
    assert "STOPPED: the pool in memory is not whole" in out and not (e / "small/DONE").exists() and (e / "small/full/final.pt").exists()


def test_a_guard_of_the_training_stops_it(world):
    d, e, near, here, fails, env = world
    (here / "full/run/GUARD_TRIPPED").write_text("entropy")
    out, _ = start(env).communicate(timeout=60)
    assert "STOPPED: train.sh has stopped: entropy" in out and not (e / "small/full/final.pt").exists()
