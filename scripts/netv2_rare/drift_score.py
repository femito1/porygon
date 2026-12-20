"""drift_score.py EVAL_DIR : the rule of DRIFT-PREREG.md. Needs every pair of every network, on the primary test's seeds."""
import json
import math
import sys
from pathlib import Path

E, N = Path(sys.argv[1]), 20000


def games(folder):
    out, void = {}, 0
    for f in sorted(folder.glob("shard-????/games.jsonl")):
        for line in open(f):
            r = json.loads(line)
            assert r["pair"] not in out, "double pair"
            void += sum(g["void"] or g["truncated"] for g in r["games"])
            out[r["pair"]] = (tuple(r["seed"]), r["score"])
    assert set(out) == set(range(N)), f"{folder}: {len(out)} pairs"
    assert void <= 0.01 * 2 * N, f"{folder}: {void} void games"
    return out


def mean_half(x):
    m = sum(x) / len(x)
    return 100 * m, 196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


names = [line.split()[0] for line in open(E / "drift/NETS")]
rare, control = games(E / "primary/rare"), games(E / "primary/control")
blind = {"control": control, **{k: games(E / "drift" / k) for k in names}}
assert len(blind) == 7
for g in blind.values():
    assert all(g[p][0] == rare[p][0] for p in rare), "other teams"
score = {k: mean_half([v[1] for v in g.values()]) for k, g in blind.items()}
r = mean_half([v[1] for v in rare.values()])
for k, (m, h) in score.items():
    d = mean_half([rare[p][1] - blind[k][p][1] for p in rare])
    print(f"{k:8s} {m:.2f} +-{h:.2f}   rare minus it {d[0]:+.2f} +-{d[1]:.2f}")
x = [m for m, _ in score.values()]
m = sum(x) / 7
s = math.sqrt(sum((v - m) ** 2 for v in x) / 6)
print(f"rare {r[0]:.2f}; blind mean {m:.2f}, sd {s:.2f}, bound {m + 2.62 * s:.2f}; rare - mean {r[0] - m:+.2f}")
print("STANDS" if r[0] > m + 2.62 * s and r[0] - m >= 1 else "WITHIN DRIFT")
d = mean_half([v[1] for v in games(E / "drift/direct").values()])
print(f"rare against control directly: {d[0]:.2f} +-{d[1]:.2f}")
