"""repeat_score.py EVAL_DIR : the rule of REPEAT-PREREG.md. Needs every pair, on the primary test's seeds and teams."""
import json
import math
import sys
from pathlib import Path

E, N = Path(sys.argv[1]), 20000
BLIND_MEAN, BOUND, MIDDLE = 73.48, 74.70, 74.10  # fixed in REPEAT-PREREG.md before the run


def games(folder):
    out, void = {}, 0
    for f in sorted(folder.glob("shard-????/games.jsonl")):
        for line in open(f):
            r = json.loads(line)
            assert r["pair"] not in out, "double pair"
            void += sum(g["void"] or g["truncated"] for g in r["games"])
            out[r["pair"]] = (tuple(r["seed"]), r["score"])
    assert set(out) == set(range(N)), f"{folder}: {len(out)} pairs"
    return out, void


def mean_half(x):
    m = sum(x) / len(x)
    return 100 * m, 196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


rep, void = games(E / "repeat/repeat")
rare, _ = games(E / "primary/rare")
assert all(rep[p][0] == rare[p][0] for p in rep), "other teams than the primary test"
print(f"void or truncated games: {void} of {2 * N}")
if void > 0.01 * 2 * N:
    print("NO VERDICT: more than 1% void games; replay on new seeds together with the blind networks")
    sys.exit(0)
r = mean_half([v[1] for v in rep.values()])
f = mean_half([v[1] for v in rare.values()])
d = mean_half([rep[p][1] - rare[p][1] for p in rep])
print(f"repeat {r[0]:.2f} +-{r[1]:.2f} against P4 (first rare network {f[0]:.2f}; repeat minus first {d[0]:+.2f} +-{d[1]:.2f})")
print(f"blind mean {BLIND_MEAN}, bound {BOUND}, middle {MIDDLE}; repeat - blind mean {r[0] - BLIND_MEAN:+.2f}; mean of the two runs - blind mean {(r[0] + f[0]) / 2 - BLIND_MEAN:+.2f}")
print("REPEATED" if r[0] > BOUND and r[0] - BLIND_MEAN >= 1 else "NOT REPEATED" if r[0] < MIDDLE else "OPEN: a third seed decides")
if (E / "repeat/direct").exists():
    try:
        x, v2 = games(E / "repeat/direct")
        m = mean_half([v[1] for v in x.values()])
        print(f"repeat against the first rare network directly: {m[0]:.2f} +-{m[1]:.2f} ({v2} void)")
    except AssertionError as e:
        print(f"direct: incomplete ({e})")
