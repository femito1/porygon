"""final_score.py SIZE_FOLDER/final TWIN_FOLDER SIGHTSEARCH_FOLDER : the final rule of PREREG.md, once. Prints no result before every pair is there. The live arm (netv2_twin, same seeds) is reported without a rule."""
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

if sys.flags.optimize:
    sys.exit("not with -O: it removes the checks")
F, TWIN, OLD = (Path(x) for x in sys.argv[1:4])
FOES, SHARDS, SIZE, ARMS = ("P3", "G"), 375, 8, ("small", "big")
PARTS = {("small", 0): (F / "small", "size-{}-{}"), ("small", 1): (F / "small", "sizenew-{}-{}"), ("big", 0): (F / "big", "size-B{}-{}"), ("big", 1): (F / "big", "sizenew-B{}-{}"),
         ("live", 0): (OLD / "live", "sightsearch-{}-{}"), ("live", 1): (TWIN / "run", "twinnew-{}-{}")}
files = {(a, h, f, k): (d, n.format(f, k)) for (a, h), (d, n) in PARTS.items() for f in FOES for k in range(SHARDS)}
missing = [n for d, n in files.values() if not (d / "done" / f"{n}.jsonl.gz").exists()]
if missing:
    sys.exit(f"NO VERDICT: {len(missing)} of {len(files)} shards missing, {missing[:3]}")
nets = {d: hashlib.sha256((d / "net.pt").read_bytes()).hexdigest() for d in {d for d, _ in PARTS.values()}}
assert nets[OLD / "live"] == nets[TWIN / "run"] and nets[OLD / "live"].startswith("363404a17d7a2527"), "another live network"
assert nets[F / "small"] != nets[F / "big"] and [nets[F / a][:16] for a in ARMS] == (F / "NETS").read_text().split(), "other networks than those that were trained"
score = {(a, f): {} for a in (*ARMS, "live") for f in FOES}
for (a, h, f, k), (d, name) in files.items():
    r = rows(str(d / "done" / f"{name}.jsonl.gz"))
    check(r, name, nets[d])
    kinds = [x["kind"] for x in r]
    assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
    score[a, f] |= {(h, k, i): s for i, s in pairs(r).items()}
keys = [(h, k, i) for h in (0, 1) for k in range(SHARDS) for i in range(SIZE)]
assert all(sorted(x) == keys for x in score.values()), "pairs"
t = json.loads((F / "worlds.json").read_text())
equal = (F / "equal.txt").read_text().strip()
print(f"{len(keys)} pairs an arm and opponent, all complete; small 64 worlds, big {t['worlds']} worlds (the same thinking time, {t['card']})\n{equal}")


def both(x):
    """Equal weight for the two opponents: mean and 95% half-width."""
    return 100 * st.mean(st.mean(x[f]) for f in FOES), 196 * math.sqrt(sum(st.variance(x[f]) / len(x[f]) for f in FOES)) / len(FOES)


def minus(a, b, keep=lambda k: True):
    return {f: [score[a, f][k] - score[b, f][k] for k in keys if keep(k)] for f in FOES}


for a in (*ARMS, "live"):
    m, h = both({f: list(score[a, f].values()) for f in FOES})
    print(f"{a} {m:.2f} +-{h:.2f}  ", "  ".join(f"{f}: {100 * st.mean(score[a, f].values()):.2f}" for f in FOES))
d = minus("big", "small")
m, h = both(d)
gained = sum(sum(x) for x in d.values())  # pairs; exact, their scores are quarters (the mean of means in floating point made +1.50 an OPEN: found by Codex)
verdict = "BIGGER (first step)" if 100 * gained >= 1.5 * sum(len(x) for x in d.values()) and m - h > 0 else "STAY" if m + h < 1 else "OPEN"
if verdict.startswith("BIGGER") and not equal.startswith("EQUAL TIME"):
    verdict = "OPEN (would be BIGGER, but the training times differ by more than 5%: it does not count if big had more, a person looks at the line above)"
print(f"big minus small: {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}] (95%)  ", "  ".join(f"{f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}" for f in FOES), "  ->", verdict)
for half, name in ((0, "old seeds"), (1, "new seeds")):  # no rule
    x, y = both(minus("big", "small", lambda k: k[0] == half))  # noqa: B023
    print(f"  {name}: {x:+.2f} +-{y:.2f}")
for a in ARMS:
    x, y = both(minus(a, "live"))
    print(f"  no rule: {a} minus live {x:+.2f} +-{y:.2f}")
