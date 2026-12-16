"""Score of PREREG.md: python scripts/netv2_transfer/score.py DIR/cells [PAIRS]"""
import json
import sys
from pathlib import Path

import numpy as np

AGES, FOES, N = ("a605", "a2035", "a4960"), ("P4", "G9s", "G9P4"), int(sys.argv[2]) if len(sys.argv) > 2 else 12288
teams = {}


def read(name, first, n):
    rows = sorted((json.loads(x) for x in (Path(sys.argv[1]) / f"{name}.jsonl").open()), key=lambda r: r["pair"])
    assert [r["pair"] for r in rows] == list(range(first, first + n)), name
    bad = sum(g["void"] or g["truncated"] for r in rows for g in r["games"])
    assert bad <= 2 * n * .002, (name, bad)
    for r in rows:
        assert teams.setdefault(r["pair"], (r["seed"], r["team_seed"])) == (r["seed"], r["team_seed"]), f"{name}: other teams"
    return np.array([r["score"] for r in rows])


cells = {f"{a}-{f}": read(f"{a}-{f}", 0, N) for a in AGES for f in FOES}
seat = {}
for new, old in (("a2035", "a605"), ("a4960", "a2035")):
    one, two = read(f"{new}-{old}", 0, N // 2), 1 - read(f"{old}-{new}", N // 2, N // 2)
    seat[new], cells[f"{new}-{old}"] = one.mean() - two.mean(), np.concatenate([one, two])
w = np.random.default_rng(0).multinomial(N, np.full(N, 1 / N), size=10000) / N
elo = {}


def show(name, x, unit=" Elo"):
    lo, hi = np.quantile(x[1:], [.025, .975])
    print(f"{name:44s} {x[0]:8.2f} [{lo:7.2f}, {hi:7.2f}]{unit}")
    return lo, hi


for c, x in cells.items():
    m = np.append(x.mean(), w @ x)  # the estimate, then the resamples
    elo[c] = 400 * np.log10(m / (1 - m))
    show(c, 100 * m, " %")
print("new network first minus second seat, points:", {k: round(100 * v, 2) for k, v in seat.items()})
counts, late = [], {}
for name, new, old in (("early", "a2035", "a605"), ("late", "a4960", "a2035")):
    mirror = elo[f"{new}-{old}"]
    show(f"{name}: mirror gain", mirror)
    for f in FOES:
        gain = elo[f"{new}-{f}"] - elo[f"{old}-{f}"]
        show(f"{name}: gain against {f}", gain)
        lo, _ = show(f"{name}: D against {f}", gain - mirror / 2)
        if name == "early" and lo > 0:
            counts.append(f)
        late[f] = gain - mirror / 2
use = [f for f in ("P4", "G9s") if f in counts]
print("opponents that can show progress:", counts)
if use:
    lo, hi = show(f"late D, mean of {' and '.join(use)}", sum(late[f] for f in use) / len(use))
    print("FAMILY-SPECIFIC" if hi < 0 else "GENERAL" if lo > 0 else "OPEN")
else:
    print("OPEN: no opponent counts")
