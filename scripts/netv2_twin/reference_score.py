"""reference_score.py SIGHTSEARCH TWIN SIGHTREF : REFERENCE.md, once: sight minus live, both with the live search, on the first 6,000 pairs (SIGHTSEARCH/{live,sight}), on the 6,000 new ones
(TWIN/run and SIGHTREF/run), and on all 12,000. No rule. Prints nothing of it before every shard is there."""
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

if sys.flags.optimize:
    sys.exit("not with -O: it removes the checks")
FIRST, TWIN, REF, FOES, SHARDS, SIZE = *map(Path, sys.argv[1:4]), ("P3", "G"), 375, 8
PARTS = {("live", 0): (FIRST / "live", "sightsearch"), ("sight", 0): (FIRST / "sight", "sightsearch"), ("live", 1): (TWIN / "run", "twinnew"), ("sight", 1): (REF / "run", "twinnew")}
NETS = {"live": "363404a17d7a2527", "sight": "7969697382c42b9d"}
files = {(a, h, f, k): (d, f"{n}-{f}-{k}") for (a, h), (d, n) in PARTS.items() for f in FOES for k in range(SHARDS)}
missing = [n for d, n in files.values() if not (d / "done" / f"{n}.jsonl.gz").exists()]
if missing:
    sys.exit(f"NOT YET: {len(missing)} of {len(files)} shards missing, {missing[:3]}")
nets = {k: hashlib.sha256((d / "net.pt").read_bytes()).hexdigest() for k, (d, _) in PARTS.items()}
assert all(v.startswith(NETS[a]) for (a, _), v in nets.items()), "another network"
score = {(a, h, f): {} for a in NETS for h in (0, 1) for f in FOES}
for (a, h, f, k), (d, name) in files.items():
    r = rows(str(d / "done" / f"{name}.jsonl.gz"))
    check(r, name, nets[a, h])
    kinds = [x["kind"] for x in r]
    assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
    score[a, h, f] |= {(k, i): s for i, s in pairs(r).items()}
keys = [(k, i) for k in range(SHARDS) for i in range(SIZE)]
assert all(sorted(x) == keys for x in score.values()), "pairs"
d = {(h, f): [score["sight", h, f][k] - score["live", h, f][k] for k in keys] for h in (0, 1) for f in FOES}
for name, halves in (("first 6,000 pairs", (0,)), ("new 6,000 pairs", (1,)), ("all 12,000 pairs", (0, 1))):
    x = {f: [v for h in halves for v in d[h, f]] for f in FOES}
    m, w = 100 * st.mean(st.mean(x[f]) for f in FOES), 196 * math.sqrt(sum(st.variance(x[f]) / len(x[f]) for f in FOES)) / len(FOES)
    print(f"{name}: sight minus live {m:+.2f} [{m - w:+.2f}, {m + w:+.2f}]; " + ", ".join(f"{f} {100 * st.mean(x[f]):+.2f} +-{196 * st.stdev(x[f]) / math.sqrt(len(x[f])):.2f}" for f in FOES))
for h, name in ((0, "first"), (1, "new")):
    print(f"  {name}: " + ", ".join(f"{a} {f} {100 * st.mean(score[a, h, f].values()):.2f}" for f in FOES for a in NETS))
