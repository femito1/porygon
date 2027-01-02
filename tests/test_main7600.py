"""The check of the main training's 7.6B network (scripts/netv2_main7600): which state is kept, the cooldown's command line, the match with TERAMATCH's pretend match program, and the rule."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import test_teramatch_driver as tm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts/netv2_main7600"


def run(w, what, **env):
    return subprocess.Popen(["bash", str(HERE / "run.sh"), what], env={**w.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@pytest.fixture
def w(tmp_path):
    w = tm.World(tmp_path)
    w.m = w.root / "main7600"
    sh = lambda c: subprocess.run(["bash", "-c", c], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    for x in ("sighted/ckpt", "deduce", "main7085/challenger", "main7600"):
        (w.root / x).mkdir(parents=True)
    for k, f in enumerate(("deduce/net.pt", "main7085/challenger/net.pt", "main7600/new.pt")):
        torch.save({"counters": {"steps": k}}, w.root / f)
    match = w.cluster / "council/h2h/spd_h2h_tera.py"
    match.write_text(match.read_text().replace('"/tera/"', '"/main7600/net.pt"'))
    s16, md5 = (lambda f: sh(f"sha256sum < {w.root / f} | cut -c1-16")), (lambda f: sh(f"md5sum < {match.parent / f} | cut -c1-8"))
    w.env |= {"M76_ROOT": str(w.root), "M76_B": str(w.cluster), "M76_PY": sys.executable, "M76_AGAIN": "0.2", "M76_TREE": str(ROOT), "M76_CODE": str(HERE), "M76_MATCH": str(match.parent), "M76_MD5": md5("spd_h2h_tera.py"), "M76_MD5_JS": md5("spd_host.js"),
              "M76_SIGHT": s16("deduce/net.pt"), "M76_MAIN": s16("main7085/challenger/net.pt"), "M76_NSH": "4", "M76_SP": "400"}
    return w


def test_keeps_the_first_state_from_7600M_on(w):
    c, save = w.root / "sighted/ckpt", lambda n, s=None: torch.save({"counters": {"steps": s or n}}, c / f"ckpt_{n:011d}.pt")
    p = run(w, "keep")
    time.sleep(1)  # an empty folder first
    save(7595012345)
    save(7600000001, 5)  # damaged: not what its name says
    (c / "ckpt_07600000002.pt").write_bytes(b"half")
    time.sleep(3)
    assert p.poll() is None and not (w.m / "base.pt").exists()
    save(7605011111)
    assert p.wait(60) == 0 and torch.load(w.m / "base.pt")["counters"]["steps"] == 7605011111 and "7605011111 decisions" in (w.m / "STATUS").read_text()


def test_match_and_rule(w):
    p = run(w, "match")
    assert p.wait(60) == 1 and "no cooled network" in (w.m / "STATUS").read_text()
    shutil.move(w.m / "new.pt", w.m / "net.pt")
    (w.p / "mock/half").touch()  # the first try at one shard leaves only half of its pairs
    p = run(w, "match")
    out = p.communicate(timeout=110)[0]
    r = (w.m / "RESULT.txt").read_text().splitlines()
    assert p.returncode == 0 and "try 1: 7 of 8 shards" in out and r[0] == "EARNS A MATCH WITH SEARCH" and r[1].startswith("against SIGHT: +") and r[2].startswith("against MAIN7085: +") and r[2].endswith("1600 pairs"), out
    one = (w.m / "shards/SIGHT/shard-0001.jsonl").read_text()
    shutil.copy(w.m / "shards/MAIN7085/shard-0001.jsonl", w.m / "shards/SIGHT/shard-0001.jsonl")
    shutil.copy(w.m / "shards/MAIN7085/shard-0001.meta.json", w.m / "shards/SIGHT/shard-0001.meta.json")
    q = subprocess.run([sys.executable, str(HERE / "score.py"), "score", str(w.m), "4", "400"], capture_output=True, text=True, env={**w.env, "PYTHONPATH": str(ROOT)})
    assert q.returncode and "is not what it should be" in q.stderr and one


def test_verdict():
    from scripts.netv2_main7600.score import verdict
    half = [0.5] * 20000
    s = lambda up, lo=0: [0.75] * up + [0.25] * lo + half[up + lo:]  # noqa: E731
    word = lambda a, b: verdict({"SIGHT": a, "MAIN7085": b}).split("\n")[0]  # noqa: E731
    assert word(s(800), s(100)) == "EARNS A MATCH WITH SEARCH"  # +1.00 and a small sure gain
    assert word(s(799), s(800)) == "NO MATCH WITH SEARCH"  # a little less than a point against SIGHT
    assert word(s(800), s(0)) == word(s(800), s(4000, 3990)) == word(s(800), s(0, 800)) == "NO MATCH WITH SEARCH"


def test_cooled_like_the_network_before():
    """the trainer's command line, the steps of the cooldown and the source are those of MAIN7085's network"""
    a, b = (ROOT / "scripts/netv2_main7085/challenger.sh").read_text(), (HERE / "run.sh").read_text()
    cmd = lambda t: t[t.index("--format gen9randombattle"):t.index('>> "$D/run/stdout.log"')].split()  # noqa: E731
    assert cmd(a) == cmd(b) and "CD=5000000" in a and "CD=5000000" in b and "PYTHONPATH=$S/sighted/src " in a and "PYTHONPATH=$S/sighted/src " in b
