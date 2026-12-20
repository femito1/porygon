"""Checks for builder-3.md. Run from the repository root: PYTHONPATH=src OMP_NUM_THREADS=4 .venv/bin/python <this file>. Reuses builder-check-2.py (silenced)."""
import contextlib, io, runpy
from math import sqrt
from pathlib import Path
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): b2 = runpy.run_path(str(Path(__file__).with_name("builder-check-2.py")))
g, S, D, w0, E, Phi, seed = (b2[k] for k in ("g", "S", "D", "w0", "E", "Phi", "seed")); TR = 33.93e6

print("== 1. cost of the payoff table, share of 33.93 M trunk multiply-adds")
def cost(k, width, rank=32):
    J = 8 + 2 * k; return 14 * J * 139 * width + 14 * 256 * rank + J * 256 * rank + 768 * rank + k * 128 * 256 + 2 * J * rank
for k in (10, 24): print(f" k={k}: round 1 {cost(k,64)/TR:.1%}, with the old opponent head {(cost(k,64)+7*1025*256+2*k*897*256)/TR:.1%}; repaired (MLP width 32, own reply scores) {cost(k,32)/TR:.1%}")

print("== 2. shrinking the drift: error of c1 + s * drift as an estimate of c2, S+P4 mean, k worlds a type")
c1, c2 = D[:, :2, :, 0], D[:, :2, :, 1]; ok = np.isfinite(c2).all((1, 2)) & np.isfinite(c1).all((1, 2)); w = w0 * ok; c1, c2 = np.where(ok[:, None, None], c1, 0), np.where(ok[:, None, None], c2, 0); dr = c2 - c1
h1, h2 = dr[:, :, :4].mean((1, 2)), dr[:, :, 4:].mean((1, 2)); m2 = E(h1 * h2, w)
nv = E(dr.var(2, ddof=1).mean(1), w) / 2; n1 = E(c1.var(2, ddof=1).mean(1), w) / 2; nt = E(c2.var(2, ddof=1).mean(1), w) / 2; nc = (nt - n1 - nv) / 2
mse = lambda s, k: (1 - s) ** 2 * m2 + (n1 + s * s * nv + 2 * s * nc) / k; best = lambda k: np.clip((m2 - nc / k) / (m2 + nv / k), 0, 1)
print(f" mean squared true drift {m2:.1f}, its noise for one world a type {nv:.1f}; s = 1/2 (Codex's pooling) beats s = 1 below k = {(nt - (n1 + nv/4 + nc)) / (m2/4):.1f}")
for k in (1, 4, 8, 16, 64): print(f"  k={k:2d}: best s {best(k):.2f}, error s=0 {mse(0,k):.1f}, s=1/2 {mse(.5,k):.1f}, s=1 {mse(1,k):.1f}, best {mse(best(k),k):.1f}")

print("== 3. match sizes, 80% power, two-sided 5%")
for e in (1.5, .76): print(f" +{e}: head to head against the parent {round((2.8*50/e)**2)} games = {round((2.8*50/e)**2/2)} pairs of two independent games; two networks against a third player {round((2.8*50*sqrt(2)/e)**2)} pairs")

print("== 4. T14: loop = loop-free, any one-step learner that is linear in its labels, with and without max")
rng = np.random.default_rng(3); n, nA = 200, 3; X = rng.normal(size=(n, 2)); act = rng.integers(0, nA, n); shift = np.array([[.5, 0], [-.5, .3], [0, -.6]])
Y = .8 * X + shift[act] + .6 * rng.normal(size=X.shape); V = lambda x: 100 / (1 + np.exp(-2 * x[:, 0] * x[:, 1] - x[:, 0])); V1 = V(Y)
def wts(x, a): k = np.exp(-((x[:, None] - X[None]) ** 2).sum(-1) / .18) * (act == a) + 1e-12 * (act == a); return k / k.sum(1, keepdims=True)
SY = np.stack([wts(Y, a) for a in range(nA)], 1); q0 = rng.normal(size=(30, 2)); S0 = np.stack([wts(q0, a) for a in range(nA)], 1)      # [board, action, lesson]
for nm, H in (("mean over a fixed policy", lambda q: q.mean(1)), ("max over our moves", lambda q: q.max(1))):
    v = V1.copy()                                                                           # loop-free: three rounds of regression on labels
    for _ in range(3): v = H(SY @ v)
    free = S0 @ v
    memo = {}                                                                                 # loop: unroll the learnt law board by board at play time (first move forced, exact sums)
    def val(i, left):
        if left == 0: return V1[i]
        if (i, left) not in memo: memo[i, left] = float(H(np.array([[sum(SY[i, a, j] * val(j, left - 1) for j in np.nonzero(SY[i, a])[0]) for a in range(nA)]]))[0])
        return memo[i, left]
    loop = np.array([[sum(S0[b, a, i] * val(i, 3) for i in np.nonzero(S0[b, a])[0]) for a in range(nA)] for b in range(30)])
    print(f" {nm}: largest difference {np.abs(loop-free).max():.1e}")
v = V1.copy(); vmax = (SY @ v).max(1); exact = S0 @ vmax                                       # two turns with max on the imagined board
phi = np.concatenate([SY @ v], 1); meanstate = (S0 @ phi).max(2); print(f" loop on the MEAN imagined board, max afterwards: never above the right value ({bool((meanstate <= exact + 1e-9).all())}), average shortfall {(exact-meanstate).mean():.1f} points")
R = 2000; est = {}
for M in (8, 64):
    out = []
    for b in range(10):
        i = rng.choice(n, p=S0[b, 0], size=R); q = np.stack([v[np.stack([rng.choice(n, p=SY[k, a], size=M) for k in i])].mean(1) for a in range(nA)], 1); out.append(q.max(1).mean() - exact[b, 0])
    est[M] = round(float(np.mean(out)), 1)
print(" max over sampled branch means, average overstatement in points:", est, "| mean of the largest of 4 unit normals", round(float(np.random.default_rng(0).normal(size=(400000, 4)).max(1).mean()), 2))
st = [32 ** i for i in (1, 2, 3)]; print(" exact max in the loop: branch-turns", sum(st), "=", round(sum(st) * (b2["stepmac"] + b2["heads"]) / TR), "trunk passes (4 moves, 8 branches, 3 imagined turns)")

print("== 5. depth: rare gain at retention k a turn; smallest k at which 4 turns beat 1, 2")
ks = np.linspace(.5, 1, 101); G = {t: np.array([g(t, k ** (t - 1)) for k in ks]) for t in (1, 2, 4, 8)}
for nm, r in (("perfect first turn", 1.), ("first-turn r^2 = .2", sqrt(.2))):
    G = {t: np.array([g(t, r * k ** (t - 1)) for k in ks]) for t in (1, 2, 4, 8)}; print(f" {nm}: 2 beats 1 from {ks[np.argmax(G[2]>G[1])]:.3f}, 4 beats 1 from {ks[np.argmax(G[4]>G[1])]:.3f}, 4 beats 2 from {ks[np.argmax(G[4]>G[2])]:.3f}, 8 beats 4 from {ks[np.argmax(G[8]>G[4])]:.3f}")

print("== 6. forecast with the plateau at 30% instead of 15%")
rng = np.random.default_rng(7); N = 400_000; NE4 = 210637 * .885; N5 = 161588 / 3.2; vd = b2["VD"]; RD = b2["RD"]
q = np.clip(rng.normal(.42, .10, N), .05, .8); q = np.where(rng.random(N) < .30, 0., q); deff = np.exp(rng.uniform(0, np.log(3), N)); rc = np.exp(rng.uniform(np.log(1.57), np.log(10), N)); lev = .032 * np.exp(rng.normal(0, .4, N)); p = q / 1.46
cap = np.minimum(.6, lev * (32e6 / deff / (1 + rc) / NE4) ** q); r2 = lambda n_, rho: np.minimum(.6, .054 * (n_ / deff / (1 + rho) / N5) ** p); mult = lambda l: ((1 - vd + vd * l) / (1 - vd)) ** 1.46; top = mult(1) - 1
ex = lambda l: cap * 6. * (mult(l) - 1) / top; rd = r2(44e6, RD); rh = r2(32e6, 1.57); harm = rng.normal(-.2, .6, N); slip = rng.normal(-.1, .5, N); sv = rng.triangular(0, .2, .6, N); f1 = np.maximum(0, rng.normal(5.56, 1.83, N)); fd = rng.normal(.9, 1.9, N)
def show(nm, v): print(f"  {nm:26s} {np.median(v):+.2f} [{np.quantile(v,.1):+.2f}, {np.quantile(v,.9):+.2f}]  P>0 {np.mean(v>0):.2f}  P>=2 {np.mean(v>=2):.2f}")
for nm, l in (("loop-free", rd), ("loop", np.clip(rd * np.exp(rng.normal(0, .5, N)), 0, 1))):
    e = ex(l); print(" " + nm); show("raw against parent", cap * 8.3 + e + harm); show("raw against Foul Play", cap * f1 + e * fd / 6 + harm); show("live search", sv * (cap * f1 + e * np.maximum(fd, 0) / 6) + slip)
m = lambda R: float(np.median(ex(np.clip(rd * R, 0, 1)) - ex(rd))); print(" lead of the loop over the loop-free head by fidelity ratio R:", {R: round(m(R), 3) for R in (1, 1.5, 2, 3, 5)}, "| perfect imagined boards:", round(float(np.median(ex(np.clip(rd / rh, 0, 1)) - ex(rd))), 2), "| ratio at perfect boards", round(float(np.median(1 / rh)), 1), "| median r_d^2, r_h^2", round(float(np.median(rd)), 3), round(float(np.median(rh)), 3))

print("== 7. deciding test: 80,000 boards, one real world each")
for f in (.11, .2):
    r2o = f / 2.57; se = 2 * sqrt(r2o) * (1 - r2o) / sqrt(80000) / r2o; se2 = se * sqrt(2); print(f" share {f}: relative error of one arm {se:.1%}, of the ratio (independent arms) {se2:.1%}, with 90% empty games {se2*sqrt(10):.1%}; at a true ratio of 2, P(estimate - 1.645 se > 1) {Phi(1/(2*se2*sqrt(10)) - 1.645):.2f} (error scaled to ratio 2)")
print(" passes:", 4e6 * 2 + 80000 * 3, "=", round((4e6 * 2 + 240000) / 440e6 * 100, 1), "% of 440 M")
