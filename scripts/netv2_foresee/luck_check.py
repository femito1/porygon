"""Independent recomputation of Codex astra's second table (2026-12-30 16:38Z, DECISION-8.md): how much of the squared advantage is predictable from the true starting position, later turns included.
Records: the luck experiment (156 positions, each played on eight times; the network's estimate for both seats at every joint turn). The square of a conditional mean is the product of two DIFFERENT continuations of the same position, never the square of one."""
import glob
import gzip
import json

import numpy as np

L = 0.754 * 0.9999
rows, skipped = [], 0
for f in sorted(glob.glob("docs/council/sessions/2026-12-14-codex-claude/evidence/luck/s*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        if r["kind"] != "root":
            continue
        for seat in (0, 1):
            first, whole = [], []
            for p in r["playouts"]:
                if p.get("broken"):
                    skipped += 1
                    continue
                v = np.array([r["value"][seat]] + [x[0][seat] for x in p["luck"]]); d = np.diff(v)
                first.append(d[0]); whole.append((d * L ** np.arange(len(d))).sum())
            a, b = np.array(first), np.array(whole); n = len(a)
            if n < 2:
                continue
            off = lambda x, y: (x.sum() * y.sum() - (x * y).sum()) / (n * (n - 1))  # mean over pairs of different continuations
            rows.append((f, r["root"], (b ** 2).mean(), off(b, b), off(a, a), off(a, b - a), off(b - a, b - a), (a ** 2).mean(), n, r["turn"]))
X = np.array([x[2:8] for x in rows]); where = {k: i for i, k in enumerate(dict.fromkeys(x[:2] for x in rows))}; g = np.array([where[x[:2]] for x in rows])
S = np.zeros((len(where), 6)); np.add.at(S, g, X)
W = np.random.default_rng(1).multinomial(len(where), np.full(len(where), 1 / len(where)), 10000) @ S
print(len(where), "positions,", sum(x[8] for x in rows) // 2, "continuations,", skipped, "broken")
def show(name, f):
    lo, hi = np.percentile([f(w) for w in W], [2.5, 97.5]); print(f"{name:66s}{f(S.sum(0)):.1%} [{lo:.1%}, {hi:.1%}]")
show("whole advantage, predictable from the position", lambda s: s[1] / s[0])
show("  first turn's part alone", lambda s: s[2] / s[0])
show("  added by predicting the later turns as well", lambda s: (s[1] - s[2]) / s[0])
show("first turn, predictable, of the first turn's own square", lambda s: s[2] / s[5])
s = S.sum(0); print("R of a perfect predictor on this measure:", round(1 / (1 - s[1] / s[0]), 2), "; the first turn holds", round(s[5] / s[0], 3), "of the whole square")
print("needed for R = 1.5: 33.3% of the square, or", f"{(1 / 3) / (s[1] / s[0]):.0%} of what a perfect predictor finds")
for t in sorted({x[9] for x in rows}):
    k = np.array([x[9] == t for x in rows]); q = X[k].sum(0); print(f"  positions at turn {t}: {q[1] / q[0]:.1%} of {k.sum()} seats")
