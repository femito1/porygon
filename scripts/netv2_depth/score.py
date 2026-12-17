"""PREREG.md: the verdict from test.jsonl.  python score.py test.jsonl"""
import json
import sys

import numpy as np

x = [json.loads(line) for line in open(sys.argv[1])]
n = np.array([r["n"] for r in x], float)
names = [k[:-2] for k in x[0] if k.endswith(" v")]
v, kl = ({a: np.array([r[f"{a} {w}"] for r in x]) for a in names} for w in ("v", "kl"))
boot = np.random.default_rng(0).multinomial(len(x), np.full(len(x), 1 / len(x)), size=2000)
size = boot @ n


def mean(d):  # per position, in thousandths
    z = 1000 * (boot @ d) / size
    return 1000 * d.sum() / n.sum(), *np.quantile(z, [.025, .975]), z


print(len(x), "games,", int(n.sum()), "positions; loss in thousandths of a nat per position")
for a in names:
    print(f"  {a:16s} who wins {mean(v[a])[0]:8.2f}   policy {mean(kl[a])[0]:8.2f}")
gaps = {"scale: late 4 over early 4": ("early4", "late4"), "late: 8 layers over 4": ("late4", "late8"), "from nothing: 8 over 4": ("new4", "new8")}
z = {}
for name, (a, b) in gaps.items():
    m, lo, hi, z[name] = mean(v[a] - v[b])
    print(f"  {name:28s} who wins {m:+.2f} [{lo:+.2f}, {hi:+.2f}]   policy {mean(kl[a] - kl[b])[0]:+.2f}")
scale, late, new = (z[k] for k in gaps)
share = [float(x) for x in np.quantile(late / scale, [.025, .5, .975])]
print(f"  share of the scale that depth adds to the late network: {share[1]:.2f} [{share[0]:.2f}, {share[2]:.2f}]")
if np.quantile(scale, .025) <= 0:
    print("OPEN: this measure does not even tell the early network from the late one")
elif share[0] > 0 and share[1] >= .25 and np.quantile(new, .025) > 0 and new.mean() >= .25 * scale.mean():
    print("DEPTH LIMITS: prepare the training fork")
elif share[2] < .25 and np.quantile(new - .25 * scale, .975) < 0:
    print("NOT DEPTH: no fork on this ground")
else:
    print("OPEN")
