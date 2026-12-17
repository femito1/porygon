"""python score.py FILES : the rule of PREREG.md. Intervals: games drawn again with replacement."""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [r for f in sys.argv[1:] for r in map(json.loads, open(f)) if "a" in r]
kind = lambda x: "switch" if x < 6 else "move" if x < 10 else "tera"
part = defaultdict(list)
for r in rows:
    p, a, b = ({int(k): v for k, v in r[n].items()} for n in ("prior", "a", "b"))
    seen = [x for x in p if p[x] >= .01]
    free, mix = max(a, key=a.get), max(seen, key=lambda x: a[x] + .01 * np.log(p[x]))
    raw = sum(p[x] * b[x] for x in p)  # what the network's own play is worth, judged by the second run
    blind = p[free] < .01
    d = {"all": 1, "blind": blind, "MIX would not search": len(seen) < 2, "blind, MIX would not search": blind and len(seen) < 2, "blind, MIX searches": blind and len(seen) > 1,
         **{f"blind {k}": blind and kind(free) == k for k in ("switch", "move", "tera")}}
    for k, on in d.items():
        if on:
            part[k].append((r["game"], a[free] - a[mix], b[free] - b[mix], b[free] - raw))
rng, games = np.random.default_rng(1), sorted({r["game"] for r in rows})
at = {g: i for i, g in enumerate(games)}
w = np.stack([np.bincount(rng.integers(len(games), size=len(games)), minlength=len(games)) for _ in range(2000)])
print(f"{len(rows)} decisions from {len(games)} games; hundredths of a win")
for k, x in part.items():
    g, v = np.array([at[y[0]] for y in x]), 100 * np.array([y[1:] for y in x])
    ww = w[:, g]
    boot = ww @ v / np.maximum(ww.sum(1, keepdims=True), 1)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    print(f"{k:28s} {len(x):5d} ({100 * len(x) / len(rows):4.1f}%)  FREE's pick over MIX's: first run {v[:, 0].mean():+5.2f}, second run {v[:, 1].mean():+5.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}]; over the network's play {v[:, 2].mean():+5.2f} [{lo[2]:+.2f}, {hi[2]:+.2f}]")
