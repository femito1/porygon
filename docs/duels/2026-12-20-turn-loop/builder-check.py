"""Numerical checks for builder-1.md. Run from the repository root: PYTHONPATH=src .venv/bin/python <this file>  (CPU, 4 threads)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
from math import erf, exp, log, pi, sqrt
import numpy as np
import torch
torch.set_num_threads(4); rng = np.random.default_rng(0)
Phi = lambda z: .5 * (1 + erf(z / sqrt(2)))
gain = lambda m, s: m * Phi(m / s) + s * exp(-.5 * (m / s) ** 2) / sqrt(2 * pi)

print("== 1. convexity (fact 8): share of the perfect gain kept by a predictor with quality r^2")
for m, s in ((-4.37, 5.75), (-4.37, 7.14), (0., 5.75)):
    print(f"m {m} s {s} perfect {gain(m,s):.3f} |", " ".join(f"r2={r2}: {gain(m, sqrt(r2)*s)/gain(m,s):.3f}" for r2 in (.05, .1, .143, .2, .3, .57)))
for s in (5.75, 7.14):
    lo, hi = 0.01, 1.
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if gain(-4.37, sqrt(mid) * s) < .5 * gain(-4.37, s) else (lo, mid)
    print(f"s {s}: r^2 for HALF the gain {hi:.3f}")

print("== 2. parameters")
from porygon.v2.model import Net, Block
net = Net(9, n_layers=4, ffn_mult=1)
P = lambda mod: sum(p.numel() for p in mod.parameters())
print("net", P(net), "one block", P(net.blocks[0]), "policy head", P(net.policy_head))

print("== 3. Lemma 2: one looped linear map reproduces arbitrary heads when q(K) <= d")
for d, K, q in ((256, 3, 1), (256, 8, 1), (256, 8, 32), (256, 3, 85), (256, 3, 100)):
    C = rng.normal(size=(q, d)); Th = [rng.normal(size=(q, d)) for _ in range(K)]
    X = np.concatenate([C] + Th[:-1]); Y = np.concatenate(Th)      # want X A = Y
    A = np.linalg.lstsq(X, Y, rcond=None)[0]; Z = C; err = 0
    for t in range(K):
        Z = Z @ A; err = max(err, np.abs(Z - Th[t]).max() / np.abs(Th[t]).max())
    print(f"d {d} K {K} q {q} qK {q*K}: largest relative error {err:.1e}; parameters loop {d*d+q*d}, heads {K*q*d}")

print("== 4. the case where sharing does bind: full description q = d, d = 32, 400 positions, risk by horizon (mean of 40)")
d, N, K = 32, 400, 4; R = np.zeros((40, 2, K))
for rep in range(40):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d))); A = .9 * Q; X = rng.normal(size=(N, d)); S = X; Ahat1 = None; Pw = np.eye(d); Ph = np.eye(d)
    for t in range(K):
        Xt = S; S = S @ A + rng.normal(size=(N, d)); Pw = Pw @ A
        if t == 0: XX, XY = Xt.T @ Xt, Xt.T @ S
        else: XX, XY = XX + Xt.T @ Xt, XY + Xt.T @ S
        R[rep, 0, t] = ((np.linalg.lstsq(X, S, rcond=None)[0] - Pw) ** 2).sum()
    Al = np.linalg.solve(XX, XY); Pw = np.eye(d)
    for t in range(K):
        Pw = Pw @ A; Ph = Ph @ Al; R[rep, 1, t] = ((Ph - Pw) ** 2).sum()
print("heads", R[:, 0].mean(0).round(2), "loop", R[:, 1].mean(0).round(2), "ratio", (R[:, 0].mean(0) / R[:, 1].mean(0)).round(2))

print("== 5. best horizon of the label at fixed computing (S+P4 simulated, G9s judges)")
sd = {1: 7.33, 2: 7.54, 3: 7.58, 4: 7.69, 6: 7.87, 8: 8.03}; sn = {1: 10.17, 2: 4.37, 3: 2.82, 4: 2.09, 6: 1.43, 8: 1.13}
s = {1: 5.75, 2: 6.42, 3: 6.71, 4: 7.00, 6: 7.10, 8: 7.14}; A9 = 9
var = {t: sd[t] ** 2 / sn[t] * 16 for t in sd}; rho = {t: 16 / sn[t] for t in sd}; cost = {t: 2 + A9 * (2 * t - 1) for t in sd}
print("variance of one world", {t: round(v, 1) for t, v in var.items()}, "rho", {t: round(v, 2) for t, v in rho.items()}, "cost", cost)
for p in (.1, .2, .345, .5):
    v = {t: s[t] ** 2 * (1 / (cost[t] * (1 + rho[t]))) ** p for t in sd}
    print(f"exponent {p}: explained variance relative to t=1", {t: round(v[t] / v[1], 2) for t in v},
          "| true result as label, tau^2 = 110, 169:", [round(t2 / s[1] ** 2 * ((2 + A9 * 36) * 18.6 / (11 * (1 + rho[1]))) ** -p, 2) for t2 in (110, 169)])
for t in (2, 4, 8):
    print(f"t={t} beats t=1 only for an exponent below {log(s[t]**2/s[1]**2)/log(cost[t]*(1+rho[t])/(cost[1]*(1+rho[1]))):.3f}")
print("exponent of fact 5:", round(log(5.37 / 3.33) / log(4), 3), " of fact 4:", round(log(3.2 / 1.3) / log(239 / 40), 3))

print("== 6. loops whose quality decays: sd explained after K loops, r_k^2 = r2^k on the k-th increment of s_t^2")
inc = np.diff([0, 5.75**2, 6.42**2, 6.71**2, 7.0**2])
for r2 in (.1, .2, .4, .8):
    e = np.sqrt(np.cumsum(inc * r2 ** np.arange(1, 5))); print(r2, "sd", e.round(3), "close gain vs K=1", (e / e[0]).round(3), "rare gain", [round(gain(-4.37, x), 3) for x in e])

print("== 7. new head: parameters and multiply-adds")
r, h, F = 32, 64, 4; inp = 4 * r + 2 * F + 2; J = 27
par = 256*r*2 + 128*256 + 768*r + (inp + 1) * h + (h + 1) + 256
mac = 14 * J * (inp * h + h) + 14 * 256 * r + J * 256 * r
trunk = 4 * 21 * (4 * 256 * 256 + 2 * 256 * 256) + 4 * 2 * 21 * 21 * 256
print("head parameters about", par, "head MAC", mac, "trunk MAC", trunk, "share", round(mac / trunk, 3))

print("== 8. what PPO already has: variance of one critic step <=", round(2500 / 36.7, 1), "points^2; one paired world", round(var[1], 1))

print("== 9. one model for facts 4 and 5: capture = G(r) / G(1), G(r) = E max(0, -u + r Z), r^2 = 5.4% (N_eff / 50.5k)^p")
ph = lambda x: np.exp(-.5 * x * x) / sqrt(2 * pi)
Ph = lambda x: .5 * (1 + torch.erf(torch.as_tensor(x / sqrt(2))).numpy())
G = lambda u, r: r * ph(u / r) - u * Ph(-u / r)
def margin(r0, c0):                                    # u such that a predictor of quality r0 keeps the share c0
    lo, hi = np.zeros_like(r0), np.full_like(r0, 4.)
    for _ in range(50):
        mid = (lo + hi) / 2; big = G(mid, r0) / G(mid, np.ones_like(r0)) > c0; lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    return lo
N5, N4 = 161588 / 3.2, 210637 * .885
one = np.ones(1); rr = lambda N_, p_: np.sqrt(np.minimum(.6, .054 * (N_ / N5) ** p_)) * one
u = margin(rr(N4, .345), .032 * one)
print("r^2 at DISTILL2", (rr(N4, .345) ** 2).round(3), "implied margin u = -m/s", u.round(2), "| predicted capture at 40 of 239 shards", (100 * G(u, rr(N4 * 40 / 239, .345)) / G(u, one)).round(2), "% (measured 1.3); with u = 0 it would be", (100 * rr(N4, .345)).round(1), "% at full size (measured 3.2)")
for N_ in (4e6, 40e6, 400e6):
    for rho_ in (1.57, 10): print(f"N {N_:.0e} rho {rho_}: r^2 {100*rr(N_/(1+rho_), .345)[0]**2:.1f}%  capture {100*(G(u, rr(N_/(1+rho_), .345))/G(u, one))[0]:.1f}%")
print("half the rare gain needs", round((.585 / .054) ** (1 / .345)), "times the data of fact 5")
print("== 9b. forecast"); n = 200_000; N0 = 40e6
p = np.clip(rng.normal(.345, .10, n), .05, .60); p = np.where(rng.random(n) < .15, 0., p)         # 15%: plateau
rc = np.exp(rng.uniform(log(1.57), log(10), n)); deff = np.exp(rng.uniform(0, log(3), n))           # close-decision noise, several positions of one game
base = .054 * np.exp(rng.normal(0, .4, n)); NE = N0 / deff / (1 + rc)
r0 = np.sqrt(np.minimum(.6, base * (N4 / N5) ** p)); r1 = np.sqrt(np.minimum(.6, base * (NE / N5) ** p))
um = margin(r0, np.minimum(.032 * np.exp(rng.normal(0, .4, n)), .9 * r0)); cap = G(um, r1) / G(um, np.ones(n))
r2 = np.minimum(.6, base * (N0 / deff / 2.57 / N5) ** p); share = 100 * r2 * s[1] ** 2 / 110
harm = rng.normal(-.2, .6, n); self_ = cap * rng.normal(8.3, .6, n) + harm
F1 = np.maximum(0, rng.normal(5.56, 1.83, n)); fp = cap * F1 + harm; live = rng.triangular(0, .2, .6, n) * cap * F1 + rng.normal(-.1, .5, n)
for name, v in (("captured share of one-turn gain, %", 100*cap), ("r^2 for c_1 on rare pairs, %", 100 * r2), ("(a) share of true difference, %", share), ("(b) raw vs parent", self_), ("(c) raw vs Foul Play", fp), ("(d) live search vs Foul Play", live)):
    print(f"{name:36s} median {np.median(v):6.2f}  80% [{np.quantile(v,.1):.2f}, {np.quantile(v,.9):.2f}]  P>0 {np.mean(v>0):.2f}  P>=2 {np.mean(v>=2):.2f}")

print("== 10. kill test: held-out r^2 for c_1 at 4 M positions")
Ne = lambda N, rr: N / (1 + rr)
for p_ in (0, .1, .15, .2, .25, .345, .5):
    r2_ = .054 * (Ne(4e6, 1.57) / (161588 / 3.2)) ** p_; c = sqrt(r2_ / 2.57); n_ = 20000; se = 2 * sqrt(r2_) * sqrt(2.57) * (1 - c * c) / sqrt(n_)
    print(f"exponent {p_}: r^2 {100*r2_:.1f}% se {100*se:.2f}%  P(estimate >= 10%) {Phi((r2_-.10)/se):.3f}")
print("match: pairs for 80% power at +1.5 points, sd 50 a game, two games a pair", round((2.8 * 50 / 1.5) ** 2 / 2))
