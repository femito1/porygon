"""score.py OLD NEW : the rule of PREREG.md, once. OLD = council/sightsearch-20261223 (its live arm), NEW = this test's folder. Prints no result before every pair is there."""
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

if sys.flags.optimize:
    sys.exit("not with -O: it removes the checks")
OLD, NEW, FOES, SHARDS, SIZE = Path(sys.argv[1]) / "live", Path(sys.argv[2]) / "run", ("P3", "G"), 375, 8
S = "363404a17d7a2527"
PARTS = {("live", 0): (OLD, "sightsearch-{}-{}"), ("twin", 0): (NEW, "twin-T{}-{}"), ("live", 1): (NEW, "twinnew-{}-{}"), ("twin", 1): (NEW, "twinnew-T{}-{}")}
files = {(a, h, f, k): (d, n.format(f, k)) for (a, h), (d, n) in PARTS.items() for f in FOES for k in range(SHARDS)}
missing = [n for d, n in files.values() if not (d / "done" / f"{n}.jsonl.gz").exists()]
if missing:
    sys.exit(f"NO VERDICT: {len(missing)} of {len(files)} shards missing, {missing[:3]}")
nets = {d: hashlib.sha256((d / "net.pt").read_bytes()).hexdigest() for d in (OLD, NEW)}
assert all(x.startswith(S) for x in nets.values()), "another network"
score = {(a, f): {} for a in ("live", "twin") for f in FOES}
for (a, h, f, k), (d, name) in files.items():
    r = rows(str(d / "done" / f"{name}.jsonl.gz"))
    check(r, name, nets[d])
    kinds = [x["kind"] for x in r]
    assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
    score[a, f] |= {(h, k, i): s for i, s in pairs(r).items()}
keys = sorted((h, k, i) for h in (0, 1) for k in range(SHARDS) for i in range(SIZE))
assert all(sorted(x) == keys for x in score.values()), "pairs"
print(f"{len(keys)} pairs an arm and opponent, all complete")


def both(x):
    """Equal weight for the two opponents: mean and 95% half-width."""
    return 100 * st.mean(st.mean(x[f]) for f in FOES), 196 * math.sqrt(sum(st.variance(x[f]) / len(x[f]) for f in FOES)) / len(FOES)


for a in ("live", "twin"):
    m, h = both({f: list(score[a, f].values()) for f in FOES})
    print(f"{a} {m:.2f} +-{h:.2f}  ", "  ".join(f"{f}: {100 * st.mean(score[a, f].values()):.2f}" for f in FOES))
d = {f: [score["twin", f][k] - score["live", f][k] for k in keys] for f in FOES}
m, h = both(d)
print(f"twin minus live: {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}] (95%)  ", "  ".join(f"{f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}" for f in FOES),
      "  ->", "BETTER" if m - h > 0 else "NOT WORTH IT" if m + h < 1 else "OPEN")
for t, name in ((0, "old seeds"), (1, "new seeds")):  # no rule
    x, y = both({f: [v for k, v in zip(keys, d[f], strict=True) if k[0] == t] for f in FOES})
    print(f"  {name}: {x:+.2f} +-{y:.2f}")
