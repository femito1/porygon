"""Is a narrow lead in the search noise? On the stored pilot (terminal.py: 2,473 decisions, 1,000 games, independent true value of every move), the live rule (largest mean + 0.01 log prior) against
keeping the network's favourite unless a challenger leads by c paired standard errors. Fixed before the run: c = 1 is the test; 64 of the 128 worlds choose (both halves in turn), mean over turns
1..8; kill if the 95% upper bound is below +1 point per game. Other c only for the shape.   python lead_test.py PILOT/done"""
import glob
import json
import sys

import numpy as np

W = np.array([1, 1, 1, 1.5, 2, 1.5, 0, 0, 0]) / 8  # columns are turns 1 2 3 4 6 8 12 16 end; the turns between are interpolated
RATE, TAU, GRID = .15, .01, (.5, 1.0, 1.5, 2.0, 3.0)
rows, games, shape = [], {}, set()
for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    for x in map(json.loads, open(f)):
        if x["kind"] == "game":
            games[f, x["id"]] = len(games)
for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    for x in map(json.loads, open(f)):
        if x["kind"] != "root":
            continue
        moves = list(x["prior"])
        p, real = np.array([x["prior"][m] for m in moves]), np.array([np.mean(x["truth"][m]) / 2 for m in moves])
        q = np.array([x["q"][m] for m in moves], float) @ W  # moves, blocks of worlds
        shape.add(q.shape[1])
        n = q.shape[1] // 2
        for half in (q[:, :n], q[:, n:2 * n]):
            s = half.mean(1) + TAU * np.log(p)
            top, fav = int(s.argmax()), int(p.argmax())
            se = (half - half[fav]).std(1, ddof=1) / n ** .5
            picks = []
            for c in GRID:
                ok = [m for m in range(len(p)) if m == fav or s[m] - s[fav] > c * se[m]]
                picks.append(max(ok, key=lambda m: s[m]))
            rows.append((games[f, x["id"]], real[top], real[fav], *(real[k] for k in picks), *(k != top for k in picks)))
z, n = np.array(rows), len(games)
g = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000)
print(len(z) // 2, "decisions", n, "games; blocks of worlds per decision", shape)
for name, d, ch in (("live rule minus favourite", z[:, 1] - z[:, 2], None), *((f"c = {c} minus live rule", z[:, 3 + i] - z[:, 1], z[:, 3 + len(GRID) + i]) for i, c in enumerate(GRID))):
    t = 100 * np.bincount(z[:, 0].astype(int), weights=d / 2, minlength=n) / RATE
    lo, hi = np.quantile(g @ t / n, [.025, .975])
    print(f"{name:28s} {t.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}] points per game" + ("" if ch is None else f"; other pick in {100 * ch.mean():.1f}%"))
