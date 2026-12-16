"""Compare opponent predictors (files of replies.py, the first one = the network of the search) on the orders that all of them scored: log loss with 5% uniform, against the first
at temperature 0.5, 95% intervals over games. python replies_mix.py FOLDER NAME NAME ... (without .jsonl)"""
import json
import sys

import numpy as np

T = (2.0, 1.4, 1.0, .7, .5, .35)
D, names = sys.argv[1], sys.argv[2:]
R = {n: {(x["game"], x["turn"], tuple(x["order"])): x for x in map(json.loads, open(f"{D}/{n}.jsonl"))} for n in names}
k = sorted(set.intersection(*(set(r) for r in R.values())))
ug, inv = np.unique([a[0] for a in k], return_inverse=True)
n = np.bincount(inv)
print(len(k), "orders", len(ug), "games")
P, L = {m: np.array([r[a]["p"] for a in k]) for m, r in R.items()}, np.array([R[names[0]][a]["legal"] for a in k])
boot = np.random.default_rng(0).multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=2000)


def loss(p, eps=.05):
    return -np.log((1 - eps) * p + eps / L)


base = loss(P[names[0]][:, 4])


def show(name, p):
    z = loss(p)
    b = (boot @ np.bincount(inv, weights=z - base)) / (boot @ n)
    print(f"{name:44s} loss {z.mean():.3f}  minus now {(z - base).mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]  below 2%: {100 * (p < .02).mean():.1f}%")


for m in names:
    for j in (1, 2, 3, 4):
        show(f"{m} T={T[j]}", P[m][:, j])
for m in names[1:]:
    for w in (.25, .5):
        show(f"{1 - w:.2f} {names[0]} T=1 + {w:.2f} {m} T=1", (1 - w) * P[names[0]][:, 2] + w * P[m][:, 2])
