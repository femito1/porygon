"""scripts/netv2_size: which number of worlds the big network gets (time_worlds.choose), and the final rule at its edges (final_score.py), on made-up shards."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from scripts.netv2_size.time_worlds import choose  # noqa: E402


def by(limit):
    return lambda c: {w: w <= limit for w in (c - 2, c, c + 2)}


@pytest.mark.parametrize("limit, start", [(24, 24), (24, 30), (24, 20), (24, 34), (64, 62), (64, 60), (62, 62), (2, 4), (12, 4)])
def test_the_largest_that_fits(limit, start):
    assert choose(by(limit), start, 64)[0] == limit


def test_none_fits_and_too_far_away():
    assert choose(by(0), 8, 64)[0] is None and choose(by(8), 60, 64)[0] is None


def test_a_number_that_passes_once_and_fails_once():
    said = iter([{30: True, 32: True, 34: True}, {34: False, 36: False, 38: False}])
    asked = []
    assert choose(lambda c: asked.append(c) or next(said), 32, 64)[0] == 32 and asked == [32, 36]


def shards(tmp_path, gain):
    """gain: foe -> quarter points that big wins over small, spread over its 6,000 pairs"""
    from scripts.netv2_ledger import deep_score, deep_tasks
    nets = {}
    F, TWIN, OLD = tmp_path / "final", tmp_path / "twin", tmp_path / "old"
    for d, text in ((F / "small", "s"), (F / "big", "b"), (TWIN / "run", "l"), (OLD / "live", "l")):
        (d / "done").mkdir(parents=True)
        (d / "net.pt").write_text(text)
        nets[d] = hashlib.sha256(text.encode()).hexdigest()
    (F / "NETS").write_text(f"{nets[F / 'small'][:16]} {nets[F / 'big'][:16]}\n")
    (F / "worlds.json").write_text(json.dumps({"worlds": 30, "card": "x"}))
    (F / "equal.txt").write_text("EQUAL TIME, made up\n")
    left = dict(gain)
    for d, names, f, big in [(d, n, f, b) for f in ("P3", "G") for d, n, b in ((F / "small", ("size-{}", "sizenew-{}"), 0), (F / "big", ("size-B{}", "sizenew-B{}"), 1), (OLD / "live", ("sightsearch-{}",), 0), (TWIN / "run", ("twinnew-{}",), 0))]:
        for name in names:
            for k in range(375):
                rows = [{"kind": "config"}]
                for p in range(8):
                    q = 0 if not big or not left[f] else (1 if left[f] > 0 else -1)
                    left[f] -= q
                    rows += [{"kind": "game", "id": f"{p}:0", "score": .5}, {"kind": "game", "id": f"{p}:1", "score": .5 + q / 2}]
                with gzip.open(d / "done" / f"{name.format(f)}-{k}.jsonl.gz", "wt", 1) as out:
                    out.write("\n".join(map(json.dumps, [*rows, {"kind": "end", "errors": 0}])))
    assert not any(left.values()) and deep_score and deep_tasks
    code = (ROOT / "scripts/netv2_size/final_score.py").read_text().replace("from deep_score import check, pairs, rows", "from deep_score import pairs, rows\ncheck = lambda *a: None")
    code = code.replace("363404a17d7a2527", nets[OLD / "live"][:16])
    copy = tmp_path / "scripts" / "netv2_size" / "final_score.py"
    copy.parent.mkdir(parents=True)
    copy.write_text(code)
    os.symlink(ROOT / "scripts/netv2_ledger", tmp_path / "scripts" / "netv2_ledger")
    r = subprocess.run([sys.executable, copy, F, TWIN, OLD], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return next(x for x in r.stdout.splitlines() if x.startswith("big minus small"))


@pytest.mark.parametrize("gain, verdict", [({"P3": -64, "G": 784}, "BIGGER"), ({"P3": -64, "G": 783}, "OPEN"), ({"P3": 0, "G": 0}, "STAY")])
def test_the_final_rule_at_its_edge(tmp_path, gain, verdict):
    line = shards(tmp_path, {k: v for k, v in gain.items()})
    assert line.split("-> ")[1].startswith(verdict), line
