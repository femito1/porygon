"""If the RARE loss were learnt perfectly, how much would play change? u = kappa*delta_hat on top of d0; gain measured on labels not used for delta_hat. Reads labels-frozen only."""
import json, re, sys
from pathlib import Path
import numpy as np
OBS = re.compile(r'"obs": "[^"]*"')
D, f, d0 = [], [], []
for p in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    for line in p.open():
        if '"kind": "root"' not in line[:40] or '"ra"' not in line: continue
        r = json.loads(OBS.sub('"obs": 0', line))
        if len(r["ra"]) != 8 or len(r["rb"]) != 8 or str(r["a"]) not in r["q"]: continue
        q = sorted(r["q"].values()); qa = r["q"][str(r["a"])]; qb = r["q"].get(str(r["b"]), r["v"])
        D.append(np.subtract(r["ra"], r["rb"])); d0.append(r["d0"])
        f.append((r["v"], qa - r["v"], qa - qb, np.log10(max(r["pa"], 1e-8)), r["pb"], r["turn"], r["a"], len(q), qa - (q[-2] if len(q) > 1 else qa)))
D, f, d0 = np.array(D, float), np.array(f, float), np.array(d0)
n = len(D); h1, h2 = D[:, ::2].mean(1), D[:, 1::2].mean(1)
sig = np.cov(h1, h2)[0, 1]
print(f"{n} roots; d0 quantiles 5/25/50/75/95%: {np.round(np.quantile(d0, [.05,.25,.5,.75,.95]),2)}; true spread {sig**.5:.3f}")
s = lambda x: 1 / (1 + np.exp(-np.clip(x, -60, 60)))
def gain(u, label, T):
    g = (s((d0 + u) / T) - s(d0 / T)) * label
    return 100 * g.mean(), 196 * g.std() / n**.5
# delta_hat from one half of the playouts (shrunk), judged on the other half
shr = sig / h1.var(); m = h1.mean()
half = m + shr * (h1 - m)
# delta_hat from the numbers, cross-fitted
Z = (f - f.mean(0)) / f.std(0); hinge = [np.maximum(f[:, j:j+1] - np.quantile(f[:, j], np.linspace(.1, .95, 8)), 0) for j in range(9)]
X = np.c_[np.ones(n), Z, *hinge, *[Z[:, i:i+1] * Z[:, i:] for i in range(9)], *[h * Z[:, 2:3] for h in hinge[:4]]]; X /= X.std(0) + 1 * (X.std(0) == 0)
def fit(A, b): return np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ b)
fold = np.random.default_rng(0).integers(0, 4, n); pred = np.zeros(n); y = D.mean(1)
for k in range(4): pred[fold == k] = X[fold == k] @ fit(X[fold != k], y[fold != k])
# an oracle: normal true deltas with the measured spread and mean, same d0 (upper bound of any learner)
z = m + sig**.5 * np.random.default_rng(1).standard_normal(n)
print(f"simple numbers, held out: share of the signal {np.cov(pred, y)[0, 1] / sig:.3f}")
print("points per 100 games FOR ONE decision with a rare move (x ~30 per game as a rough total); +- 95%")
for T in (1.0, 0.5):
    for k in (2, 5, 10, 20, 40, 80, 160):
        a, b = gain(k * half, h2, T); c, d = gain(k * pred, y, T)
        o = 100 * ((s((d0 + k * z) / T) - s(d0 / T)) * z).mean()
        print(f"T {T} kappa {k:4d}: half the playouts {a:+.4f}+-{b:.4f} (x30 {30*a:+.2f})   simple numbers {c:+.4f}+-{d:.4f} (x30 {30*c:+.2f})   oracle {o:+.4f} (x30 {30*o:+.2f})")
