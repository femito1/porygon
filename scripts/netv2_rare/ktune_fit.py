"""KTUNE: the noise ratio that learning itself shows, and the best K at equal cost (KTUNE-PREREG.md).
log share = quadratic in log x, x = N / (1 + rho / K); rho is free and compared with the labels' own sigma^2 / Var(r).
usage: ktune_fit.py LEARN.npz [c0/c1 ...]"""
import sys
import numpy as np
z = np.load(sys.argv[1]); c, boot = z["cells"], z["boot"]; N, K, dr = c[:, 0], c[:, 1], c[:, 2].astype(int); R = np.exp(np.linspace(np.log(.5), np.log(200), 240)); G = np.arange(1, 65)
cell = sorted({(n, k) for n, k in zip(N, K)}); n_, k_ = np.array(cell).T

def fit(s):  # s: mean share per cell -> rho, coefficients, rms error of log share; cells weigh by their precision (WT)
    y = np.log(np.maximum(s, 1e-4)); best = None
    for r in R:
        x = np.log(n_ / (1 + r / k_)) - np.log(5e4); A = np.c_[np.ones(len(x)), x, x * x]; w = np.linalg.lstsq(A * WT[:, None], y * WT, rcond=None)[0]; e = (((A @ w - y) * WT)**2).sum() / (WT**2).sum()
        if best is None or e < best[0]: best = (e, r, w, A)
    return best[1], best[2], best[0]**.5, best[3]
means = lambda s, d: np.array([np.mean([s[i] for j in d for i in idx[(n, k, j)]]) for n, k in cell])
idx = {}
for i in range(len(N)): idx.setdefault((N[i], K[i], dr[i]), []).append(i)
D = dr.max() + 1; s0 = means(z["share"], range(D)); WT = np.maximum(s0, 1e-4) / np.array([means(boot[:, b], range(D)) for b in range(boot.shape[1])]).std(0); rho, w, rms, A = fit(s0)
g = np.random.default_rng(0); B = boot.shape[1]; bs = []
for b in range(B):
    s = means(boot[:, b], g.integers(0, D, D)); bs.append((s, fit(s)[0]))
S = np.array([x[0] for x in bs]); RB = np.array([x[1] for x in bs]); q = lambda x: np.quantile(x, [.025, .975])
print("share of the true variance, % [95%], model"); fitd = np.exp(A @ w)
for i, (n, k) in enumerate(cell): print(f"  N {int(n):7d} K {int(k)}  {100 * s0[i]:5.2f} [{100 * q(S[:, i])[0]:.2f}, {100 * q(S[:, i])[1]:.2f}]  {100 * fitd[i]:5.2f}   top5 {100 * z['top'][(N == n) & (K == k)].mean():+.2f}")
for n in sorted(set(n_)):
    at = {int(k): i for i, (m, k) in enumerate(cell) if m == n}
    print(f"  N {int(n)}: K 8 minus " + ", ".join(f"K {k}: {100 * (s0[at[8]] - s0[at[k]]):+.2f} [{100 * q(S[:, at[8]] - S[:, at[k]])[0]:+.2f}, {100 * q(S[:, at[8]] - S[:, at[k]])[1]:+.2f}]" for k in (1, 2, 4)))
print(f"rho from learning: {rho:.1f} [{q(RB)[0]:.1f}, {q(RB)[1]:.1f}]; rms error of log share {rms:.3f}")
for c0 in map(float, sys.argv[2:]):
    eff = lambda r: 1 / ((c0 + G) * (1 + r / G)); e = eff(rho); kb = [G[eff(r).argmax()] for r in RB]; loss = [1 - eff(r)[7] / eff(r).max() for r in RB]
    print(f"c0/c1 {c0:g}: best K {G[e.argmax()]} {q(kb).tolist()}; budget wasted at K 8: {100 * (1 - e[7] / e.max()):.1f}% [{100 * q(loss)[0]:.1f}, {100 * q(loss)[1]:.1f}]; " + " ".join(f"K{k}:{100 * e[k-1] / e.max():.0f}" for k in (1, 2, 4, 8, 12, 16, 32)))
