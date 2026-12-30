"""scripts/netv2_sighted/py: the main line goes on from the state with the most steps, told or kept on the home disk."""
import os
import subprocess
import sys
from pathlib import Path

import torch

D = Path(__file__).resolve().parent.parent / "scripts/netv2_sighted"


def test_goes_on_from_the_newest_state(tmp_path):
    for x in ("ckpt", "src/porygon/v2"):
        (tmp_path / x).mkdir(parents=True)
    for x in ("porygon", "porygon/v2"):
        (tmp_path / "src" / x / "__init__.py").touch()  # or the installed package would be taken
    (tmp_path / "newest.py").write_text((D / "newest.py").read_text())
    (tmp_path / "src/porygon/v2/train.py").write_text("import sys; print(' '.join(sys.argv[1:]))")

    def state(path, n):
        torch.save({"counters": {"steps": n}}, path)
        return str(path)

    def argv(*args):
        env = {**os.environ, "SIGHTED_DIR": str(tmp_path), "SIGHTED_PYTHON": sys.executable, "PYTHONPATH": ""}
        return subprocess.run([str(D / "py"), "-u", "-m", "porygon.v2.train", *args], env=env, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    old, told = state(tmp_path / "old.pt", 5), state(tmp_path / "told.pt", 100)
    assert argv("--resume", old, "--resume", told, "--x") == f"--resume {old} --resume {told} --x"  # nothing kept
    state(tmp_path / "ckpt/ckpt_090.pt", 90)
    assert argv("--resume", told).endswith(told)
    kept = state(tmp_path / "ckpt/ckpt_120.pt", 120)
    (tmp_path / "ckpt/ckpt_130.pt").write_text("half written")
    assert argv("--resume", told, "--y") == f"--resume {told} --y --resume {kept}"
    assert argv("--resume", str(tmp_path / "gone.pt")).endswith(kept)


def test_fast_code_until_it_fails_or_does_not_end(tmp_path):
    trainer = "import sys; from pathlib import Path; a = sys.argv[1:]; print('CODE', ' '.join(a))\n"
    for c in ("src", "src-fast"):
        for x in ("porygon", "porygon/v2"):
            (tmp_path / c / x).mkdir(parents=True)
            (tmp_path / c / x / "__init__.py").touch()
        (tmp_path / c / "porygon/v2/train.py").write_text(trainer.replace("CODE", c)
            + "if '--crash' in a: raise SystemExit(1)\nif '--opp-fast-attempt' in a: Path(a[a.index('--opp-fast-attempt') + 1]).unlink()\n")
    (tmp_path / "newest.py").write_text("raise SystemExit(1)")
    attempt, verdict = tmp_path / "fast-attempt", tmp_path / "fast-verdict.json"

    def argv(job, *args):
        env = {**os.environ, "SIGHTED_DIR": str(tmp_path), "SIGHTED_PYTHON": sys.executable, "PYTHONPATH": "", "SLURM_JOB_ID": job}
        r = subprocess.run([str(D / "py"), "-u", "-m", "porygon.v2.train", *args], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == ("--crash" in args), r.stderr
        return r.stdout.strip()
    assert argv("1", "--x") == "src --x"
    (tmp_path / "FAST").touch()
    assert argv("1", "--x") == "src --x"  # the new code is not there
    (tmp_path / "src-fast/porygon/v2/fastpool.py").touch()
    kept = f"src-fast --x --opp-fast all --snapshot-cache 160 --opp-fast-attempt {attempt}"
    trial = f"{kept} --opp-fast-trial {verdict}"
    assert argv("1", "--x") == trial and not attempt.exists()
    assert argv("1", "--x") == trial  # ended as it should without a verdict: measured again
    assert argv("1", "--x", "--crash") == trial.replace("--x", "--x --crash") and "job 1 " in attempt.read_text()
    assert argv("2", "--x") == "src --x" and argv("3", "--x") == "src --x"  # another job: the proven code
    attempt.unlink()  # someone has looked
    verdict.write_text('{"verdict": "PASSED", "overall": 1.18}')
    assert argv("4", "--x") == kept  # no second trial
    assert argv("4", "--x", "--crash").startswith("src-fast") and argv("5", "--x") == "src --x"
    attempt.unlink()
    verdict.write_text('{"verdict": "FAILED", "overall": 1.02}')
    assert argv("6", "--x") == "src --x" and not attempt.exists()
    verdict.unlink(), (tmp_path / "FAST").unlink()
    assert argv("7", "--x") == "src --x"
