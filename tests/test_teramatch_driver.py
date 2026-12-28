"""The training comparison of the Tera inputs (scripts/netv2_teramatch) with a pretend trainer and a pretend match program: every way it can go wrong without anybody watching that Codex's check of 2026-12-28 named."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
S0, U0 = 5685054256, 132511

TRAINER = r'''
import argparse, os, random, sys, time, torch
from pathlib import Path
p = argparse.ArgumentParser(); a = p.add_argument
for x in ("--seed", "--total-steps", "--snapshot-every", "--checkpoint-every"): a(x, type=int)
for x in ("--resume", "--run-dir", "--pool-dir"): a(x, type=Path)
o, _ = p.parse_known_args()
ck = torch.load(o.resume, weights_only=False); s, upd = ck["counters"]["steps"], ck["counters"]["updates"]; tera = ck["tera"]
R = o.run_dir; (R / "checkpoints").mkdir(parents=True, exist_ok=True); L = Path(os.environ["MOCK"])
snaps = sorted(o.pool_dir.glob("*.pt"), key=lambda q: q.stat().st_mtime)
assert all(int(q.stem) <= s for q in snaps), "opponents from the future"
def say(x): print(x, flush=True)
say(f"seed {o.seed} resume {o.resume} opponents {len(snaps)} newest {snaps[-1].name}")
def save(path): ck["counters"] = dict(steps=s, updates=upd); torch.save(ck, str(path) + ".tmp"); os.replace(str(path) + ".tmp", path)
nc, ns = (s // o.checkpoint_every + 1) * o.checkpoint_every, (s // o.snapshot_every + 1) * o.snapshot_every
random.seed(o.seed); slow = float(os.environ.get("MOCK_SLEEP", 0))
def once(what, at):  # a file MOCK/what with a step number: happens once, at the first update after it
    f = L / what
    if f.exists() and at > int(f.read_text()): f.unlink(); return True
while s < o.total_steps:
    n = 41000 + random.randrange(900); s += n; upd += 1; time.sleep(slow)
    say(f"2026-12-29 17:00:00 upd {upd} steps {s:,} (+{n}) sps {random.gauss(800 if tera else 1000, 20):.0f} collect_sps 1 kl 0.01 plf 0 mix {'0.49/0.00/0.00/0.51' if once('bots', s) else '0.49/0.34/0.13/0.04'} dst - dval -")
    if once("guard", s): (R / "GUARD_TRIPPED").write_text("collapse\n"); save(R / "checkpoints" / f"ckpt_{s:011d}.pt"); time.sleep(60)
    if s >= ns: torch.save({"steps": s}, o.pool_dir / f"{s:011d}.pt"); ns = (s // o.snapshot_every + 1) * o.snapshot_every
    if s >= nc: save(R / "checkpoints" / f"ckpt_{s:011d}.pt"); nc = (s // o.checkpoint_every + 1) * o.checkpoint_every
    if once("crash", s): os._exit(1)
save(R / "final_model.pt")
'''
UPGRADE = 'import sys, torch\nc = torch.load(sys.argv[1], weights_only=False); c["tera"] = True; torch.save(c, sys.argv[2])\n'
MATCH = r'''
import argparse, hashlib, json, os, random, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("cmd")
for x in ("--a", "--b", "--out", "--format", "--v2-src", "--device"): p.add_argument(x)
for x in ("--pairs", "--shard", "--seed", "--workers", "--progress"): p.add_argument(x, type=int)
p.add_argument("--overwrite", action="store_true"); a = p.parse_args()
res = lambda s: ["v2", os.path.realpath(s[3:].split(",")[0]), 0.5]
gain = float(os.environ.get("MOCK_GAIN", 0.05)); rng = random.Random(a.seed * 1000 + a.shard); first = a.shard * a.pairs; exp = hashlib.sha1(json.dumps([a.a, a.b, a.seed]).encode()).hexdigest()[:12]
pa = 0.5 + (gain if "/tera/" in a.a else -gain); f = Path(a.out) / f"shard-{a.shard:04d}.jsonl"
if (Path(os.environ["MOCK"]) / "half").exists() and a.shard == 1: (Path(os.environ["MOCK"]) / "half").unlink(); a.pairs //= 2
rows = []
for i in range(first, first + a.pairs):
    g = [{"winner": "A" if rng.random() < pa else "B", "turns": 9, "void": False} for _ in range(2)]
    rows.append(json.dumps({"exp": exp, "pair": i, "games": g, "shard": a.shard, "score": sum(x["winner"] == "A" for x in g) / 2}))
f.write_text("\n".join(rows) + "\n")
f.with_suffix(".meta.json").write_text(json.dumps({"exp": exp, "a_resolved": res(a.a), "b_resolved": res(a.b), "format": a.format, "seed": a.seed, "shard": a.shard, "first": first, "end": first + a.pairs, "pairs": a.pairs,
    "own_tera_visible": [True, True], "env_v22a": True, "status": "done", "encoder": "v2"}))
'''


class World:
    def __init__(self, p):
        self.p, self.cluster, self.root = p, p / "B", p / "R"
        self.d, tree = self.root / "teramatch", self.root / "teramatch/tree"
        sight = self.cluster / "council/sight-20261220"
        for x in (self.cluster / "pkmnbot", self.cluster / "runs/g9/1-1/G9P4", sight / "sight/pool/frozen", self.cluster / "council/h2h", tree / "src/porygon/v2", tree / "scripts/netv2_teramatch", p / "near", p / "bin", p / "mock"):
            x.mkdir(parents=True)
        (self.cluster / "pkmnbot/common.sh").write_text("true\n")
        for x in ("train.sh", "budget.py", "eval.sh", "score.py", "rehearse.sh"):
            shutil.copy(ROOT / "scripts/netv2_teramatch" / x, tree / "scripts/netv2_teramatch" / x)
        (tree / "scripts/netv2_teramatch/upgrade.py").write_text(UPGRADE)
        (tree / "scripts/netv2_teramatch/gpucheck.py").write_text('print("ACCEPTED on Mock")\n')
        (tree / "src/porygon/v2/train.py").write_text(TRAINER)
        for x in ("src/porygon/__init__.py", "src/porygon/v2/__init__.py"):
            (tree / x).touch()
        (self.cluster / "council/h2h/spd_h2h_tera.py").write_text(MATCH)
        (self.cluster / "council/h2h/spd_host.js").write_text("//\n")
        torch.save({"counters": {"steps": S0, "updates": U0}, "tera": False}, sight / "sight-300.pt")
        torch.save({"counters": {"steps": 7, "updates": 1}}, self.cluster / "runs/g9/1-1/G9P4/final_model.pt")
        self.pool = sight / "sight/pool"
        for k in range(12):
            f = self.pool / f"{5685012734 - 2500000 * k:011d}.pt"
            torch.save({}, f)
            os.utime(f, (1.7e9 - 1000 * k,) * 2)
        for k in range(3):
            torch.save({}, self.pool / f"frozen/best-{k}.pt")
        sh = lambda c, **k: subprocess.run(["bash", "-c", c], check=True, capture_output=True, text=True, **k).stdout.strip()  # noqa: E731
        (self.d / "CODE").write_text(sh("find . -type f ! -path '*__pycache__*' | sort | xargs sha256sum", cwd=tree) + "\n")
        (self.d / "POOL").write_text(sh("find . -type f -name '*.pt' -printf '%s %P\\n' | sort -k2", cwd=self.pool) + "\n")
        (self.d / "poolcheck.txt").write_text("15 files, 1 s\n")
        (p / "bin/nvidia-smi").write_text('#!/bin/sh\ncase "$*" in *memory*) echo "900 MiB, 50 %";; *) echo "NVIDIA A40";; esac\n')
        (p / "bin/nvidia-smi").chmod(0o755)
        s16 = lambda f: sh(f"sha256sum {f} | cut -c1-16")  # noqa: E731
        self.sha, self.triple = s16(sight / "sight-300.pt"), f"{s16(self.d / 'CODE')} {s16(self.d / 'POOL')} {s16(sight / 'sight-300.pt')}"
        (self.d / "READY").write_text(self.triple + "\n")
        md5 = lambda f: sh(f"md5sum < {f} | cut -c1-8")  # noqa: E731
        self.env = {**os.environ, "PATH": f"{p / 'bin'}:{os.environ['PATH']}", "TM_B": str(self.cluster), "TM_DIR": str(self.d), "TM_TREE": str(tree), "TM_NEAR": str(p / "near"), "TM_PY": sys.executable, "TM_SHA": self.sha,
                    "TM_MATCH": str(self.cluster / "council/h2h"), "TM_MD5": md5(self.cluster / "council/h2h/spd_h2h_tera.py"), "TM_MD5_JS": md5(self.cluster / "council/h2h/spd_host.js"), "TM_AGAIN": "1", "TM_FEW": "1", "TM_TEST": "1",
                    "TM_NSH": "4", "TM_SP": "200", "MOCK": str(p / "mock"), "TM_M1": "400000", "TM_M2": "800000", "TM_CD": "200000", "TM_CKPT": "120000", "SLURM_JOB_ID": "1", "TM_END": "9999999999"}
        self.inline = self.cluster / "runs/g9/INLINE_CMD"

    def start(self, script="train.sh", **env):
        return subprocess.Popen(["bash", str(self.d / "tree/scripts/netv2_teramatch" / script)], env={**self.env, **env}, stdout=open(self.p / "out.txt", "a"), stderr=subprocess.STDOUT, start_new_session=True)

    def run(self, script="train.sh", **env):
        return self.start(script, **env).wait(150)

    def status(self):
        return (self.d / "STATUS").read_text()

    def happens(self, what, at):
        (self.p / "mock" / what).write_text(str(at))


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


def test_whole_comparison_with_a_crash(w):
    w.happens("crash", S0 + 600000)
    w.happens("half", 0)  # the first try at one shard leaves only half of its pairs
    assert w.run() == 0, w.status() + (w.p / "out.txt").read_text()[-2000:]
    s = w.status()
    assert (w.d / "DONE").exists() and not w.inline.exists() and not list((w.p / "near").iterdir())
    assert "control second: from ckpt_" in s and "seed 9123202" in s and "G9P4's last state kept" in s
    assert (w.d / "TIME").read_text().startswith("EQUAL TIME") and s.count(": whole, ") == 6
    assert (w.d / "eval/RESULT.txt").read_text().startswith("ADVANCE: D = +") and "try 1: 3 of 4 shards are whole" in s


def test_guard_seen_after_the_job_was_cut_off(w):
    w.happens("guard", S0 + 200000)
    p = w.start()
    for _ in range(300):
        time.sleep(0.2)
        if list((w.p / "near").glob("*/control/first/run/GUARD_TRIPPED")):
            break
    os.killpg(p.pid, 9)  # the machine is gone before the script looks; what it had copied by then:
    near = next((w.p / "near").glob("ws-*/control/first"))
    shutil.copytree(near, w.d / "control/first", dirs_exist_ok=True)
    assert w.run(SLURM_JOB_ID="2") == 1
    assert "guard: collapse" in (w.d / "FAILED").read_text() and not (w.d / "control/first/final.pt").exists()
    assert next((w.p / "near").glob("ws-teramatch-1")).exists(), "work of another job is not deleted"


def test_missing_opponent_stops_the_start(w):
    next(w.pool.glob("*.pt")).unlink()
    p = w.start()
    for _ in range(300):  # it waits for the file as long as the job lasts
        time.sleep(0.2)
        if (w.p / "out.txt").read_text().count("opponents missing") >= 2:
            break
    else:
        pytest.fail((w.p / "out.txt").read_text())
    os.killpg(p.pid, 9)
    p.wait()
    assert not list((w.p / "near").glob("*/control/first/stdout.log")) and not (w.d / "FAILED").exists()


def test_bots_instead_of_opponents(w):
    w.happens("bots", S0 + 100000)
    assert w.run() == 1 and "wrong opponents in update" in (w.d / "FAILED").read_text()


def test_not_without_the_rehearsal(w):
    (w.d / "READY").write_text("something else\n")
    assert w.run() == 1 and "READY" in (w.d / "FAILED").read_text()


def test_rehearsal(w):
    (w.d / "READY").unlink()
    env = {"TM_ROOT": str(w.root), "MOCK_SLEEP": "0.4", "TM_KILL_AFTER": "0.3", "TM_NSH": "2"}
    assert w.run("rehearse.sh", **env) == 0, (w.p / "out.txt").read_text()[-3000:]
    assert (w.d / "READY").read_text().strip() == w.triple and "killed on purpose" in (w.root / "teramatch-rehearsal/STATUS").read_text()
    assert "seed 9123901" in (w.root / "teramatch-rehearsal/STATUS").read_text() and not (w.d / "STATUS").exists()


def finished(w, unequal=False):
    """a training that is over, without running it"""
    for arm in ("control", "tera"):
        s, u = S0, U0
        torch.save({"counters": {"steps": s, "updates": u}}, w.d / f"{arm}.pt")
        for stage, n in (("first", 60), ("second", 60), ("cd", 10)):
            q = w.d / arm / stage
            q.mkdir(parents=True)
            lines = []
            for _ in range(n):
                s, u = s + 41000, u + 1
                lines.append(f"x upd {u} steps {s:,} (+41000) sps {500 if unequal and arm == 'tera' else 1000} kl 0.01 plf 0 mix 0.49/0.34/0.13/0.04 dst -")
            (q / "stdout.log").write_text("\n".join(lines) + "\n")
            torch.save({"counters": {"steps": s, "updates": u}}, q / "final.pt")


def budget(w, *a):
    return subprocess.run([sys.executable, str(ROOT / "scripts/netv2_teramatch/budget.py"), str(w.d), *a], capture_output=True, text=True)


def test_missing_log_lines_and_unequal_time(w):
    finished(w)
    assert budget(w, "end").stdout.startswith("EQUAL TIME: control 1.48 h, tera 1.48 h")
    log = w.d / "tera/first/stdout.log"
    whole = log.read_text()
    log.write_text("\n".join(whole.splitlines()[20:]) + "\n")  # the beginning
    assert budget(w, "end").returncode and "updates missing" in budget(w, "check", "tera", "first").stderr
    log.write_text("\n".join(whole.splitlines()[:-1]) + "\n")  # the end
    assert "the log ends at" in budget(w, "check", "tera", "first").stderr
    log.write_text(whole.replace("plf 0", "plf 3"))
    assert "could not be loaded" in budget(w, "check", "tera", "first").stderr
    shutil.rmtree(w.d / "tera"), shutil.rmtree(w.d / "control")
    finished(w, unequal=True)
    out = budget(w, "end").stdout
    assert out.startswith("NOT EQUAL TIME")
    (w.d / "TIME").write_text(out)
    assert w.run("eval.sh") == 0 and (w.d / "eval/RESULT.txt").read_text().startswith("NO VERDICT, nothing was played")


def test_swapped_shards_are_played_again(w):
    finished(w)
    (w.d / "TIME").write_text(budget(w, "end").stdout)
    assert w.run("eval.sh") == 0
    first, o = (w.d / "eval/RESULT.txt").read_text(), w.d / "eval/9130101/shards"
    assert first.startswith("ADVANCE")
    (w.d / "eval/RESULT.txt").unlink()
    for x in (".jsonl", ".meta.json"):  # shards 0 and 1 change names
        (o / f"shard-0000{x}").rename(o / "t")
        (o / f"shard-0001{x}").rename(o / f"shard-0000{x}")
        (o / "t").rename(o / f"shard-0001{x}")
    (o / "shard-0002.jsonl").write_text("".join(json.dumps({**json.loads(x), "games": []}) + "\n" for x in (o / "shard-0002.jsonl").read_text().splitlines()))
    assert w.run("eval.sh") == 0 and (w.d / "eval/RESULT.txt").read_text() == first


def test_void_games_and_settings_from_outside(w):
    finished(w)
    (w.d / "TIME").write_text(budget(w, "end").stdout)
    assert w.run("eval.sh") == 0
    f, args = w.d / "eval/9130101/shards/shard-0000.jsonl", [str(w.d / "tera/cd/final.pt"), str(w.d / "control/cd/final.pt"), "9130101", "200"]
    good = [json.loads(x) for x in f.read_text().splitlines()]

    def accepted(game):
        other = {"A": 1.0, "tie": 0.5, "B": 0.0}[good[0]["games"][1]["winner"]]
        r = {**good[0], "games": [game, good[0]["games"][1]], "score": ({"A": 1.0, "tie": 0.5, "B": 0.0}[game["winner"]] + other) / 2}
        f.write_text("".join(json.dumps(x) + "\n" for x in [r, *good[1:]]))
        return subprocess.run([sys.executable, str(ROOT / "scripts/netv2_teramatch/score.py"), "shard", str(f), *args], capture_output=True).returncode == 0

    assert accepted({"winner": "tie", "turns": 0, "void": True}) and accepted({"winner": "B", "turns": 3, "void": False})
    assert not accepted({"winner": "A", "turns": 5, "void": True}) and not accepted({"winner": "tie", "turns": 0, "void": False})
    for x in ("train.sh", "eval.sh"):  # the line that clears them, as it is
        line = next(y for y in (ROOT / "scripts/netv2_teramatch" / x).read_text().splitlines() if "compgen" in y)
        env = {"PATH": os.environ["PATH"], "TM_M1": "1", "TM_FEW": "0", "PYTHONOPTIMIZE": "1"}
        out = lambda **k: subprocess.run(["bash", "-c", f"set -u\n{line}\necho \"${{TM_M1:-}}${{TM_FEW:-}}${{PYTHONOPTIMIZE:-}}\""], env={**env, **k}, capture_output=True, text=True).stdout.strip()  # noqa: E731
        assert out() == "" and out(TM_TEST="1") == "10"


def test_first_listing_fails(tmp_path, monkeypatch):
    from porygon.fastenv_v2 import FastCollector as C
    c = object.__new__(C)
    c.pool_dir, c.opp_fn, c.opp_fn_many, c.p_frozen, c._snaps, c._frozen, c._snaps_t = tmp_path, len, None, 0.5, [], [], -1e9
    (tmp_path / "1.pt").touch(), (tmp_path / "frozen").mkdir(), (tmp_path / "frozen/a.pt").touch()
    real = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, x: (_ for _ in ()).throw(OSError("gone")) if self.name == "frozen" else real(self, x))
    with pytest.raises(OSError):
        c._list_snapshots()
    monkeypatch.setattr(Path, "glob", real)
    assert len(c._list_snapshots()) == len(c._frozen) == 1
    c._snaps_t = -1e9
    monkeypatch.setattr(Path, "glob", lambda self, x: (_ for _ in ()).throw(OSError("gone")))
    assert len(c._list_snapshots()) == len(c._frozen) == 1, "a later failure keeps the earlier lists"


def test_verdicts():
    sys.path.insert(0, str(ROOT))
    from scripts.netv2_teramatch.score import verdict
    half = [0.5] * 1000
    v = lambda up, void=0: verdict([([0.75] * up + half[up:], void), (half, 0)], "EQUAL TIME").split(":")[0]  # noqa: E731
    assert v(0) == "CLOSED" and v(80) == "ADVANCE" and v(76) == "UNDECIDED" and v(80, 41) == "VOID" and v(80, 40) == "ADVANCE"
