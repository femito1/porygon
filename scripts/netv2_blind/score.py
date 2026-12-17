"""python score.py FILES : the rule of PREREG.md. Intervals: games drawn again with replacement."""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

tried = [r for f in sys.argv[1:] for r in map(json.loads, open(f)) if r["status"] != "no choice"]
print("positions tried:", dict(Counter(r["status"].split(":")[0] for r in tried)))
rows = [r for r in tried if r["status"] == "ok"]
kind = lambda x: "switch" if x < 6 else "move" if x < 10 else "tera"  # noqa: E731
part = defaultdict(list)
for r in rows:
    p, a, b = ({int(k): v for k, v in r[n].items()} for n in ("prior", "a", "b"))
    free, mix = r["free"], r["mix"]
    raw = lambda q: sum(p[x] * q[x] for x in p)  # noqa: E731 - the network's own play
    skip = sum(x >= .01 for x in p.values()) < 2
    ours = raw if skip else lambda q: q[mix]  # where MIX does not search it plays a sample of the network
    blind = p[free] < .01
    end = {int(k): v for k, v in (r.get("end") or {}).items()}
    d = {"all": 1, "BLIND": blind, "blind, MIX would not search": blind and skip, "blind, MIX searches": blind and not skip, "not blind": not blind,
         **{f"blind {k}": blind and kind(free) == k for k in ("switch", "move", "tera")}}
    for k, on in d.items():
        if on:
            part[k].append((r["game"], a[free] - ours(a), b[free] - ours(b), end[free] - end[mix] if end else np.nan))
rng, games = np.random.default_rng(1), sorted({r["game"] for r in rows})
at = {g: i for i, g in enumerate(games)}
w = np.stack([np.bincount(rng.integers(len(games), size=len(games)), minlength=len(games)) for _ in range(4000)])


def mean(g, v):
    g, v = g[~np.isnan(v)], v[~np.isnan(v)]
    if len(v) < 30:
        return None
    ww = w[:, g]
    n = ww.sum(1)
    lo, hi = np.quantile((ww @ v)[n > 0] / n[n > 0], [.025, .975])
    return v.mean(), lo, hi, len(v)


show = lambda m: "too few" if m is None else f"{m[0]:+5.2f} [{m[1]:+.2f}, {m[2]:+.2f}] ({m[3]})"  # noqa: E731
print(f"{len(rows)} decisions from {len(games)} games; FREE's pick over what MIX plays, in hundredths of a win")
kept = {}
for k, x in part.items():
    g, v = np.array([at[y[0]] for y in x]), 100 * np.array([y[1:] for y in x], dtype=float)
    kept[k] = [mean(g, v[:, i]) for i in range(3)]
    print(f"{k:28s} {100 * len(x) / len(rows):5.1f}%  first run {show(kept[k][0])}  second run {show(kept[k][1])}  to the end {show(kept[k][2])}")
_, b, e = kept.get("BLIND", [None] * 3)
if b is None or e is None or len(rows) < .9 * len(tried):
    print("NO VERDICT: too few positions")
elif b[2] < 1:
    print("BELOW TARGET: blind spots are worth less than 1; no training on them")
elif b[1] > 1 and e[1] > 0:
    print("REAL, also without the critic: design the fork")
elif b[1] > 1 and e[2] < 0:
    print("CRITIC: the gain is the critic's own error")
else:
    print("OPEN")
