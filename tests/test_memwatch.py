"""scripts/netv2_sighted/memwatch.sh: writes down what cannot be given back, restarts the trainer once at two readings in a row within 8 GiB of the limit, and not again before a reading below the line."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/netv2_sighted/memwatch.sh"
G = 1 << 30


def stat(folder, anon, shmem):
    t = folder / "new"
    t.write_text(f"anon {int(anon * G)}\nfile 1\nshmem {int(shmem * G)}\nkernel_stack 0\npagetables 0\nslab_unreclaimable 0\n")
    t.replace(folder / "memory.stat")


def until(ok, seconds=10):
    end = time.time() + seconds
    while time.time() < end and not ok():
        time.sleep(0.05)
    return ok()


def run(tmp_path, runs_writable=True):
    local, runs, c = tmp_path / "local", tmp_path / "runs", tmp_path / "c"
    (local / "run").mkdir(parents=True), c.mkdir()
    if runs_writable:
        runs.mkdir()
    (c / "memory.max").write_text(str(96 * G))
    stat(c, 40, 42)
    trainer = tmp_path / "python"  # its command line is what the watch looks for; it counts the signals
    trainer.symlink_to(sys.executable)
    code = f"import signal, time\nn = 0\ndef h(*_):\n    global n\n    n += 1\n    open({str(tmp_path / 'signals')!r}, 'w').write(str(n))\nsignal.signal(signal.SIGINT, h)\nopen({str(tmp_path / 'up')!r}, 'w')\nwhile True: time.sleep(0.05)\n"
    (tmp_path / "porygon/v2").mkdir(parents=True)
    (tmp_path / "porygon/v2/train.py").write_text(code)
    t = subprocess.Popen([str(trainer), "-u", "-m", "porygon.v2.train", "--run-dir", f"{local}/run", "--x"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)})
    assert until((tmp_path / "up").exists)
    w = subprocess.Popen(["bash", str(SCRIPT), str(local), str(runs)], env={**os.environ, "MW_CGROUP": str(c), "MW_EVERY": "0.1", "MW_KEEP": str(tmp_path / "keep"), "MW_PYTHON": str(trainer), "LOCAL_RESTART": ""}, start_new_session=True)
    return local, runs, c, t, w, lambda: int((tmp_path / "signals").read_text() or 0) if (tmp_path / "signals").exists() else 0


def test_one_restart_until_memory_falls(tmp_path):
    local, runs, c, t, w, signals = run(tmp_path)
    try:
        log = local / "run/mem.log"
        assert until(lambda: log.exists() and log.read_text().count("programs") >= 3)
        assert "room 14336 MiB" in log.read_text() and signals() == 0 and not (runs / "restart").exists()
        stat(c, 47, 42)
        assert until(lambda: signals() == 1) and (runs / "restart").exists()
        time.sleep(1)
        assert signals() == 1, "memory did not fall: no second restart"
        assert "no other one" in log.read_text()
        stat(c, 30, 42)
        time.sleep(0.5)
        stat(c, 47, 42)
        assert until(lambda: signals() == 2)
        second = subprocess.run(["bash", str(SCRIPT), str(local), str(runs)], env={**os.environ, "MW_CGROUP": str(c)}, timeout=5)
        assert second.returncode == 0, "one watch a job"
    finally:
        os.killpg(w.pid, signal.SIGKILL), t.kill()


def test_keeps_the_two_newest_checkpoints(tmp_path):
    local, runs, c, t, w, signals = run(tmp_path)
    try:
        d, keep = local / "run/G9q/checkpoints", tmp_path / "keep"
        d.mkdir(parents=True)
        for i in range(1, 5):
            (d / "x").write_text(f"state {i}")
            (d / "x").rename(d / f"ckpt_{i:011d}.pt")
            os.utime(d / f"ckpt_{i:011d}.pt", (1000 + i, 1000 + i))
            assert until((keep / f"ckpt_{i:011d}.pt").exists)
        assert until(lambda: sorted(x.name for x in keep.iterdir()) == ["ckpt_00000000003.pt", "ckpt_00000000004.pt"]) and (keep / "ckpt_00000000004.pt").read_text() == "state 4"
    finally:
        os.killpg(w.pid, signal.SIGKILL), t.kill()


def test_no_signal_without_the_flag(tmp_path):
    """Without the flag the job script would take the trainer's end for the end of the run."""
    local, runs, c, t, w, signals = run(tmp_path, runs_writable=False)
    try:
        stat(c, 47, 42)
        assert until(lambda: "cannot be written" in (local / "run/mem.log").read_text() if (local / "run/mem.log").exists() else False) and signals() == 0
    finally:
        os.killpg(w.pid, signal.SIGKILL), t.kill()
