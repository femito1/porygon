"""Referee's own check of BRIEF fact 8: does the normal formula give the gain of perfect foresight?
Written without using codex-check.py. Gains in points per decision."""
from pathlib import Path
from statistics import NormalDist
import numpy as np
N = NormalDist()
d = np.load(Path.home() / '.cache/porygon/reader/d.npz')
top, T, seed = d['top'], d['t'][:, 2].astype(float), d['seed']
w = np.where(top, d['high'] / top.sum(), d['others'] / (~top).sum()); w /= w.sum()
diff = 100 * (d['wa'][:, :2].astype(float) - d['wb'][:, :2])
def E(x, w): return (w * x).sum() / w.sum()
def cov(x, y, w): return E(x * y, w) - E(x, w) * E(y, w)
def stats(w):
    out = []
    for t in (1, 2, 3, 4, 6, 8, 12):
        x = diff[..., t - 1]
        l, r = np.nanmean(x[:, :, :4], 2).mean(1), np.nanmean(x[:, :, 4:], 2).mean(1)
        c = (l + r) / 2; ok = np.isfinite(c); ww = w * ok; c = np.where(ok, c, 0); l = np.where(ok, l, 0); r = np.where(ok, r, 0)
        vt = cov(l, r, ww); s = cov(c, T, ww) / vt**.5; m = E(T, ww)
        normal = m * N.cdf(m / s) + s * N.pdf(m / s)
        z = (c - E(c, ww)) / cov(c, c, ww)**.5
        jensen = E(np.maximum(m + s * z * (cov(c, c, ww) / vt)**.5, 0), ww)   # deattenuated slope on noisy c: upper bound
        shape = E(np.maximum(m + s * z, 0), ww)                              # right spread, measured shape
        # actual gain of thresholding a fit made on the other seeds, true results
        kurt = E(z**4, ww)
        out.append((t, s, normal, jensen, shape, kurt))
    return np.array(out)
full = stats(w)
u = np.unique(seed); g = np.array_split(np.random.default_rng(0).permutation(u), 20)
jk = np.array([stats(w * ~np.isin(seed, k)) for k in g]); se = (19 / 20 * ((jk - jk.mean(0))**2).sum(0))**.5
print('turn  spread      normal      jensen-upper  measured-shape  kurtosis')
for a, b in zip(full, se):
    print(f'{int(a[0]):4d}  ' + '  '.join(f'{x:5.2f}±{y:4.2f}' for x, y in zip(a[1:], b[1:])))
m = E(T, w); print('mean true difference', round(m, 2))

print('\nDrift after turn 1 (c_t - c_1, paired), true variance in points^2 from split halves')
def half(x): return np.nanmean(x[..., :4], -1), np.nanmean(x[..., 4:], -1)
for t in (1, 2, 4, 8):
    y = diff[..., t - 1] - (diff[..., 0] if t > 1 else 0)
    (s1, s2), (p1, p2) = half(y[:, 0]), half(y[:, 1])
    ok = np.isfinite(s1 + s2 + p1 + p2); ww = w[ok]
    v = lambda a, b: cov(a[ok], b[ok], ww)
    m1 = (s1 + s2) / 2; m2 = (p1 + p2) / 2
    print(f't={t}  S {v(s1, s2):6.2f}  P4 {v(p1, p2):6.2f}  shared {v(m1, m2):6.2f}   mean drift S {E(m1[ok], ww):+.2f}  P4 {E(m2[ok], ww):+.2f}')
    if t > 1:   # does the drift say anything about the judge's true result beyond turn 1?
        one = np.nanmean(diff[:, :, :, 0], (1, 2)); dr = (m1 + m2) / 2
        o2 = ok & np.isfinite(one); X = np.column_stack([np.ones(o2.sum()), one[o2], dr[o2]]); W = w[o2, None]
        b = np.linalg.solve(X.T @ (W * X), X.T @ (W[:, 0] * T[o2])); print('      judge result ~ turn1, drift: slopes', b[1:].round(3))

print('\nHow many imagined branches does the drift need? (turn 4, paired, S+P4 half each)')
y = diff[..., 3] - diff[..., 0]; ok = np.isfinite(y).all((1, 2)); ww = w[ok]; y = y[ok]
halves = [(y[:, :, i::2]).mean((1, 2)) for i in (0, 1)]
sig = cov(*halves, ww); noise = E(y.var(2, ddof=1).mean(1), ww)
print(f'signal variance of the mixture drift {sig:.1f}, noise of one branch pair {noise:.0f}')
for M in (8, 16, 32, 64, 256): print(f'  {M:3d} branches: share of the drift kept {sig / (sig + noise / M):.0%}, trunk passes {5.64 * M / 8:.0f}')

print('\nBest number of turns by retention per turn (measured shape); r0 = quality at turn 1')
Z = {}
for t in (1, 2, 3, 4, 6, 8):
    c = np.nanmean(diff[..., t - 1], 2).mean(1); k = np.isfinite(c); c = np.where(k, c, 0); wk = w * k
    Z[t] = (wk, (c - E(c, wk)) / cov(c, c, wk)**.5, full[[1, 2, 3, 4, 6, 8, 12].index(t), 1])
for r0 in (1., .2**.5):
    for k in (1, .95, .9, .85, .8):
        rare = {t: E(np.maximum(m + r0 * k**(t - 1) * s * z, 0), wk) for t, (wk, z, s) in Z.items()}
        close = {t: k**(t - 1) * s for t, (wk, z, s) in Z.items()}
        print(f'  r0 {r0:.2f} keep {k}: rare best {max(rare, key=rare.get)} turns', {t: round(v, 3) for t, v in rare.items()}, '| close best', max(close, key=close.get))
