"""Checks for builder-2.md. Run from the repository root: PYTHONPATH=src OMP_NUM_THREADS=4 .venv/bin/python <this file>.  Sections A (stored data), B (loop module), C (theorems on a small game), D (forecast, power)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
from math import erf, exp, log, pi, sqrt
from pathlib import Path
import numpy as np
Phi = lambda z: .5 * (1 + erf(z / sqrt(2)))

print("== A. stored worlds, judge G9s, S+P4 simulated")
d = np.load(Path.home() / ".cache/porygon/reader/d.npz"); top, T, seed = d["top"].astype(bool), d["t"].astype(float), d["seed"]
w0 = np.where(top, d["high"] / top.sum(), d["others"] / (~top).sum()); D = 100 * (d["wa"].astype(float) - d["wb"].astype(float)); H = [1, 2, 3, 4, 6, 8, 12]
E = lambda x, w: (w * x).sum() / w.sum()
cov = lambda x, y, w: E(x * y, w) - E(x, w) * E(y, w)
S, Z, RHO, M0 = {}, {}, {}, {}
for t in H:
    x = D[:, :2, :, t - 1]; l, r = np.nanmean(x[:, :, :4], 2).mean(1), np.nanmean(x[:, :, 4:], 2).mean(1); ok = np.isfinite(l + r); w = w0 * ok; l, r = np.where(ok, l, 0), np.where(ok, r, 0)
    c = (l + r) / 2; vt = cov(l, r, w); S[t] = cov(c, T[:, 2], w) / sqrt(vt); Z[t] = ((c - E(c, w)) / sqrt(cov(c, c, w)), w); RHO[t] = 16 * (cov(c, c, w) - vt) / vt; M0[t] = E(T[:, 2], w)
g = lambda t, q: E(np.maximum(M0[t] + q * S[t] * Z[t][0], 0), Z[t][1])          # gain of a predictor of quality q, measured shape
def half(t, f=.5):
    lo, hi = 0., 1.
    for _ in range(50): mid = (lo + hi) / 2; lo, hi = (mid, hi) if g(t, mid) < f * g(t, 1) else (lo, mid)
    return hi ** 2
print("A1 rare gain by r^2 (measured shape), share of the perfect gain of the SAME turn")
for t in (1, 2, 4, 8): print(" turn", t, "perfect", round(g(t, 1), 2), {r2: round(g(t, sqrt(r2)) / g(t, 1), 3) for r2 in (.05, .143, .2, .3)}, "half at r^2", round(half(t), 3), "= data of fact 5 times", round((half(t) / .054) ** (1 / .345)))
print("A2 horizon by GAIN at fixed computing, share curve 5.4% (N_eff/50.5k)^.345, budget 44 M passes (Monte Carlo labels | bootstrapped labels, cost 11, rho of turn 1)")
N5 = 161588 / 3.2
for B in (44e6, 440e6):
    mc = {t: sqrt(min(.6, .054 * (B / (2 + 9 * (2 * t - 1)) / (1 + RHO[t]) / N5) ** .345)) for t in H}; td = sqrt(min(.6, .054 * (B / 11 / (1 + RHO[1]) / N5) ** .345))
    print(f" {B:.0e}", {t: (round(g(t, mc[t]), 3), round(g(t, td), 3)) for t in H})
print("A3 does the critic drift? a calibrated critic has c_t = c_1. True variance of c_t - c_1 (points^2, halves) and its correlation with nothing: simulated opponent S, P4")
for o, nm in ((0, "S"), (1, "P4")):
    for t in (2, 4, 8):
        x = D[:, o, :, t - 1] - D[:, o, :, 0]; l, r = np.nanmean(x[:, :4], 1), np.nanmean(x[:, 4:], 1); ok = np.isfinite(l + r); w = w0 * ok; l, r = np.where(ok, l, 0), np.where(ok, r, 0)
        y = D[:, o, :, 0]; a, b = np.nanmean(y[:, :4], 1), np.nanmean(y[:, 4:], 1); cr = (cov(l, b, w) + cov(r, a, w)) / 2
        us = np.unique(seed); jk = np.array([cov(l, r, w * (seed != s)) for s in us]); se = sqrt((len(us) - 1) * jk.var())
        print(f"  {nm} turn {t}: mean shift {E((l+r)/2, w):+.2f}, true variance {cov(l, r, w):.1f} +- {se:.1f}, slope on c_1 {cr / cov(a, b, w):+.2f}; variance of c_1 {cov(a, b, w):.1f}")
print("A4 Codex's .95 chain judged by gain, not spread:", {k: {t: round(g(t, k ** (t - 1)), 2) for t in H} for k in (.95, .9, .8, .7)})
p0 = sqrt(.054)
print("A5 same with first quality r1^2 = .2:", {k: {t: round(g(t, sqrt(.2) * k ** (t - 1)), 3) for t in H} for k in (.95, .9, .8)})

print("A6 decomposition of c_K = c_1 + drift, S+P4 mean, points^2; agreed = covariance of the S half and the P4 half (what is not opponent-specific)")
for t in (2, 4, 8):
    dr = D[:, :2, :, t - 1] - D[:, :2, :, 0]; m4 = np.isfinite(dr).all((1, 2)); w = w0 * m4; dr = np.where(m4[:, None, None], dr, 0); bar = dr.mean(2)
    within = E(dr.var(2, ddof=1).mean(1), w); tr = (cov(bar[:, 0], bar[:, 0], w) + cov(bar[:, 1], bar[:, 1], w)) / 2 - within / 8; ag = cov(bar[:, 0], bar[:, 1], w)
    print(f"  turn {t}: one-world noise of the paired drift {within:.0f}, true {tr:.1f}, agreed S/P4 {ag:.1f}, rho {within / ag:.1f}")
    if t == 2: RD = within / ag
VD = 1 - (S[1] / S[4]) ** 2; print("A7 share of the turn-4 spread^2 against G9s that is NOT in turn 1 (orthogonal split):", round(VD, 3), " one-turn head's gain share ((1-v)^1.46):", round((1 - VD) ** 1.46, 3), "x 14.3 =", round(14.3 * (1 - VD) ** 1.46, 2), "points, measured one-turn 8.3")

print("\n== B. the loop module")
import torch, torch.nn as nn
from porygon.v2.model import Block
class TurnLoop(nn.Module):
    """z [N,21,64]; one application = one turn. Groups: field, ours, theirs, moves, event tokens (our action, reply, chance code)."""
    def __init__(s, d=256, w=64, C=4, layers=2):
        super().__init__(); s.C = C
        s.inp = nn.ModuleList(nn.Linear(d, w) for _ in range(4)); s.own = nn.Parameter(torch.zeros(3, w)); s.mv = nn.Linear(128, w); s.rep = nn.Parameter(torch.zeros(4, w)); s.code = nn.Embedding(C, w)
        s.step = nn.ModuleList(Block(w, 4, 2, [(0, 1), (1, 7), (7, 13), (13, 21), (21, 24)]) for _ in range(layers))
        for b in s.step:
            nn.init.zeros_(b.proj.weight); nn.init.zeros_(b.proj.bias)
            for f in b.ffn: nn.init.zeros_(f[2].weight); nn.init.zeros_(f[2].bias)
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, w), nn.GELU(), nn.Linear(w, o))
        s.prior, s.pi, s.rq, s.drift, s.act = mlp(3 * w, C), mlp(4 * w, 1), nn.Linear(3 * w, w), mlp(4 * w, 2), nn.Linear(w, 1); nn.init.zeros_(s.drift[2].weight); nn.init.zeros_(s.drift[2].bias)
    def turn(s, z, ta, tj, c):
        h = torch.cat([z, torch.stack([ta, tj, s.code(c)], 1)], 1)
        for b in s.step: h = b(h, None)
        return h[:, :21]
    def read(s, z): return s.drift(torch.cat([z[:, 0], z[:, 1:7].mean(1), z[:, 7:13].mean(1), z[:, 13:].mean(1)], -1))
net = TurnLoop(); cnt = lambda m: sum(p.numel() for p in m.parameters())
z = torch.randn(5, 21, 64); out = net.turn(z, z[:, 1], z[:, 7], torch.zeros(5, dtype=torch.long)); print("identity at the start:", bool(torch.allclose(out, z)), "drift zero:", bool((net.read(z) == 0).all()))
w, n, L_ = 64, 24, 2; stepmac = L_ * (n * 4 * w * w + 2 * n * n * w + n * 4 * w * w); heads = 14 * (4 * w * w + w) + 28 * w + 3 * w * w + 3 * w * w + 4 * w + 4 * w * w + 2 * w + 13 * w
A_, M_, K_ = 4, 8, 4; tot = A_ * M_ * (K_ - 1) * (stepmac + heads); TR = 33.93e6
print("parameters", cnt(net), "of which the two shared blocks", cnt(net.step), f"| MAC a branch-turn {stepmac/1e6:.2f} M + heads {heads/1e6:.2f} M; A=4, M=8, K=4: {tot/1e6:.0f} M = {tot/TR:.1f} trunk passes; same shape with the simulator {A_*M_*K_*2} passes")

print("\n== C. theorems on a small random game (40 boards, 2 first moves)")
rng = np.random.default_rng(1); nS = 40; P = rng.dirichlet(np.full(nS, .15), nS); Pa = rng.dirichlet(np.full(nS, .15), (2, nS)); V = rng.uniform(0, 100, nS); dl = P @ V - V
cK = lambda K: Pa @ np.linalg.matrix_power(P, K - 1) @ V
print("C1 drift identity, largest error over K = 1..8:", max(np.abs(cK(K) - (Pa @ V + sum(Pa @ np.linalg.matrix_power(P, k - 1) @ dl for k in range(1, K)))).max() for K in range(1, 9)))
F = rng.normal(size=(nS, 10)); s0 = rng.integers(0, nS, 3000); s1 = np.array([rng.choice(nS, p=P[i]) for i in s0]); Ah = np.linalg.lstsq(F[s0], F[s1], rcond=None)[0]; cr = rng.normal(size=10); wk = cr.copy()
for _ in range(4): wk = np.linalg.lstsq(F[s0], F[s1] @ wk, rcond=None)[0]
print("C2 linear loop against bootstrapped loop-free head, 4 turns, largest difference:", np.abs(F @ np.linalg.matrix_power(Ah, 4) @ cr - F @ wk).max())
hp = rng.uniform(.3, 1, 2000); sig = lambda h: 100 / (1 + np.exp(-12 * (h - .25))); step = lambda h, r: np.where(h > 0, np.maximum(0, h - np.where(r < .5, .05, .30)), 0.)
def roll(h, M):
    x = np.repeat(h[:, None], M, 1)
    for _ in range(3): x = step(x, rng.random(x.shape))
    return sig(x).mean(1)
m = hp.copy()
for _ in range(3): m = (step(m, np.zeros_like(m)) + step(m, np.ones_like(m))) / 2
t_ = roll(hp, 4000); print(f"C3 three turns of 5%/30% damage, critic 100/(1+e^(-12(h-.25))): rms error mean board {sqrt(((sig(m)-t_)**2).mean()):.1f} points, bias {(sig(m)-t_).mean():+.1f}; 8 branches {sqrt(((roll(hp,8)-t_)**2).mean()):.1f}, bias {(roll(hp,8)-t_).mean():+.1f}")

u = rng.random((2000, 8, 3)); x = np.repeat(hp[:, None], 8, 1); nxt = lambda f, y: (f(step(y, np.zeros_like(y))) + f(step(y, np.ones_like(y)))) / 2; est = nxt(sig, hp).copy()
for k in range(2): x = step(x, u[:, :, k]); est = est + (nxt(sig, x) - sig(x)).mean(1)
print(f"C4 same 8 branches, but turn 1 exact and only the expected drift read off the branches: rms error {sqrt(((est-t_)**2).mean()):.1f}, bias {(est-t_).mean():+.1f}")

print("\n== D. forecast without the normal gain formula"); n = 400_000; NE4 = 210637 * .885
q = np.clip(rng.normal(.42, .10, n), .05, .8); q = np.where(rng.random(n) < .15, 0., q); deff = np.exp(rng.uniform(0, log(3), n)); rc = np.exp(rng.uniform(log(1.57), log(10), n)); lev = .032 * np.exp(rng.normal(0, .4, n)); p = q / 1.46
cap = lambda N: np.minimum(.6, lev * np.maximum(N / deff / (1 + rc) / NE4, 1e-9) ** q)
r2 = lambda N, rho: np.minimum(.6, .054 * (N / deff / (1 + rho) / N5) ** p)
vd = 1 - (S[1] / S[4]) ** 2; mult = lambda lam: ((1 - vd + vd * lam) / (1 - vd)) ** 1.46
fp1 = np.maximum(0, rng.normal(5.56, 1.83, n)); fpd = rng.normal(.9, 1.9, n); harm, slip = rng.normal(-.2, .6, n), rng.normal(-.1, .5, n); surv = rng.triangular(0, .2, .6, n)
def show(nm, v): print(f"  {nm:34s} {np.median(v):6.2f}  [{np.quantile(v,.1):.2f}, {np.quantile(v,.9):.2f}]  P>0 {np.mean(v>0):.2f}  P>=2 {np.mean(v>=2):.2f}")
def arm(nm, N1, lam):
    c = cap(N1); e = c * (mult(lam) - 1) / (mult(1) - 1)              # e: captured part of the drift's 6.0 points
    print(nm, "median captured one-turn", round(np.median(c), 3), "lambda", round(float(np.median(lam)), 2)); r = r2(N1, 1.57)
    show("(a) share of true rare diff %", 100 * r * S[1] ** 2 * (1 + lam * vd / (1 - vd)) / 110); b = c * 8.3 + e * 6.0 + harm; show("(b) raw vs parent", b); show("(c) raw vs Foul Play", c * fp1 + e * fpd + harm); show("(d) live search", surv * (c * fp1 + e * np.maximum(fpd, 0)) + slip); return b
z0 = np.zeros(n); b1 = arm("head only, 40 M positions", 40e6, z0); NT = 44e6; rd = r2(NT, RD); f = np.exp(rng.normal(0, .5, n))
lam = np.clip(rd * f, 0, 1); bL = arm("LOOP, 32 M positions + 44 M transitions", 32e6, lam); bB = arm("bootstrapped loop-free head, same data", 32e6, np.clip(rd, 0, 1))
print("  loop - head", [round(float(x), 2) for x in np.quantile(bL - b1, (.1, .5, .9))], "P>0", round(float(np.mean(bL > b1)), 2), "| loop - bootstrapped head", [round(float(x), 2) for x in np.quantile(bL - bB, (.1, .5, .9))])
for q_ in (.345, .42, .504): print(f"  break-even lambda against the head at exponent {q_}: {((1/.8)**(q_/1.46)-1)*(1-vd)/vd:.3f};  lambda for +1 point over the head at captured 12%: {((1/.8**q_*(1+1/(8.3*.12)))**(1/1.46)-1)*(1-vd)/vd:.2f}")
print("  largest possible lead of the loop over the head (lambda = 1), points:", round(float(np.median(cap(32e6)) * 14.3 - np.median(cap(40e6)) * 8.3), 2), "; needed fidelity f_L = .138 r_h^2 / r_d^2:", round(.138 * float(np.median(r2(32e6, 1.57)) / np.median(rd)), 3))
print("  median r_h^2 (quality of one-turn lessons)", round(float(np.median(r2(32e6, 1.57))), 3), "median r_d^2 (quality of the drift critic)", round(float(np.median(rd)), 3))

print("\n== E. Codex's numbers")
need = lambda del_, sd: ((1.645 + .842) * sd / del_) ** 2
print("E1 games for 80% power (its sd 2.45):", {x: round(need(x, 2.45)) for x in (.2, .1, .05, .02)}, " per-decision size of +1 raw point at 36.7 decisions:", round(1 / 36.7, 3), "; Codex's own expected gain of its whole head a decision:", round(.175 * .8 * 1.704, 3))
print("E2 power of 929 games for .027:", round(Phi(.027 * sqrt(929) / 2.45 - 1.645), 3), "for .10:", round(Phi(.10 * sqrt(929) / 2.45 - 1.645), 3))
print("E3 raw vs parent if opportunities are 36.7 x own share x instead of 2.473:", {o: round(o * .175 * .8 * 1.704, 2) for o in (1, 2.473, 5, 10)})
print("E4 its mean U 1.704 from gains at r^2 in shape terms: turn-2 rare gain at projected sd 1.704 =", round(g(2, 1.704 / S[2]), 3), "points a rare decision; r^2", round((1.704 / S[2]) ** 2, 3))
