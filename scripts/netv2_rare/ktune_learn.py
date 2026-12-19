"""KTUNE step 2b: how much a head learns from N positions with K pairs each (KTUNE-PREREG.md). Many heads are trained side by side on the saved features.
Within a draw all K share positions, batches and first weights, and the pairs of K are the first K of one shuffle, so K is compared like with like.
Two learning rates per head; the rate and the moment to stop are chosen on the validation games. Test: share of the true variance explained, all 8 pairs.
usage: ktune_learn.py FEATS.pt OUT.npz [draws] [N,N,... or ""] [MORE_GLOB]
MORE_GLOB (step 3): extra pairs of training positions; K = 4, 8, 16 on N positions, and K = 16 on the 0.755 N that cost as much as K = 8 on N (c0/c1 = 16.7)."""
import glob, json, re, sys, time
import numpy as np, torch
src, out = sys.argv[1:3]; draws = int(sys.argv[3]) if len(sys.argv) > 3 else 12
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time(); say = lambda *x: print(f"{time.time() - t0:6.0f}s", *x, flush=True)
z = torch.load(src, weights_only=False); X = z["x"].to(dev); D = z["D"].to(dev); tr, va, te = (torch.as_tensor(z[k], device=dev) for k in ("tr", "va", "te"))
LRS, B, EP = (1e-3, 2.5e-4), 512, 6; Y = D.mean(1); d = X.shape[-1]; w = d // 4
if len(sys.argv) > 5:
    at = {g: i for i, g in enumerate(z["games"])}; E = np.full((len(D), 8), np.nan, np.float32)
    for path in sorted(glob.glob(sys.argv[5])):
        with open(path) as fh:
            seed = json.loads(fh.readline())["seed"]
            for line in fh:
                if line.startswith('{"kind": "root"') and line.endswith("\n"):
                    x = json.loads(re.sub(r'"obs": "[^"]*"', '"obs": 0', line)); e = np.subtract(x["ra"], x["rb"]); i = at.get(f"{seed}:{x['id']}")
                    if i is not None and len(e) == 8: E[i] = e
    E = torch.from_numpy(E).to(dev); tr = tr[~torch.isnan(E[tr, 0])]; u, v = D[tr].mean(1), E[tr].mean(1)
    D16 = torch.cat([D, E], 1); say(f"{len(tr)} training positions with 16 pairs; old against new pairs: correlation {torch.corrcoef(torch.stack([u, v]))[0, 1]:.3f} (about 0.33 expected), means {u.mean():+.4f} {v.mean():+.4f}")
Ns = [int(n) for n in sys.argv[4].split(",")] if len(sys.argv) > 4 and sys.argv[4] else [len(tr) // q for q in ((4, 2, 1) if len(sys.argv) > 5 else (8, 4, 2, 1))]
jobs = [j for n in Ns for j in ([(n, n, (4, 8, 16), D16), (round(.755 * n), n, (16,), D16)] if len(sys.argv) > 5 else [(n, n, (1, 2, 4, 8), D)])]

def fwd(p, x):  # p: one head each [H, ...]; x [B, 2, d] -> [H, B] score of a minus score of b
    h = torch.nn.functional.gelu(torch.matmul(x.reshape(1, -1, d), p[0]) + p[1]); s = (h @ p[2]).reshape(H, -1, 2); return s[..., 0] - s[..., 1]
def predict(p, idx):
    with torch.no_grad(): return torch.cat([fwd(p, X[idx[i:i+2048]].float()) for i in range(0, len(idx), 2048)], 1)

yt = Y[te]; sig = torch.cov(torch.stack([D[te, ::2].mean(1), D[te, 1::2].mean(1)]))[0, 1]; gb = torch.Generator(dev).manual_seed(1)
W = torch.stack([torch.bincount(torch.randint(len(te), (len(te),), device=dev, generator=gb), minlength=len(te)).float() for _ in range(300)])  # bootstrap weights over test games
def share(P, W):  # [m, n], [b, n] -> [m, b]; the same resamples for every head, so differences between K are paired
    W = W / W.sum(1, keepdim=True); mp, my = P @ W.T, W @ yt; c = (P * yt) @ W.T - mp * my; v = (P * P) @ W.T - mp**2; return c * c.abs() / v.clamp_min(1e-12) / sig
def top5(p):  # true delta of the 5% it likes best, the choice repeated in every resample
    o = p.argsort(descending=True); w = W[:, o]; w = w * (w.cumsum(1) <= len(te) / 20); return (w @ yt[o]) / w.sum(1)
cells, sh, boot, top, tb = [], [], [], [], []
for N, base, KS, TD in jobs:
    H = len(KS) * len(LRS); lr = torch.tensor([x for _ in KS for x in LRS], device=dev)
    for dr in range(draws):
        g = torch.Generator(dev).manual_seed(1000 * dr + base % 997); rows = tr[torch.randperm(len(tr), device=dev, generator=g)[:N]]
        cum = torch.gather(TD[rows], 1, torch.rand(N, TD.shape[1], device=dev, generator=g).argsort(1)).cumsum(1); T = torch.stack([cum[:, k - 1] / k for k in KS for _ in LRS])
        a1 = (6 / (d + w))**.5; p = [(torch.rand(1, d, w, device=dev, generator=g) * 2 - 1).mul(a1).repeat(H, 1, 1), torch.zeros(H, 1, w, device=dev), torch.zeros(H, w, 1, device=dev)]
        for q in p: q.requires_grad_(True)
        m = [torch.zeros_like(q) for q in p]; v = [torch.zeros_like(q) for q in p]; per = N // B; ep = round(EP * max(1, (len(tr) / N)**.5)); steps = ep * per; every = max(1, per // 4)
        best = torch.full((H,), float((Y[va]**2).mean()), device=dev); bp = [q.detach().clone() * 0 for q in p]; when = torch.zeros(H, device=dev); order = rows[:0]; s = 0
        while s < steps:
            if s % per == 0: order = torch.randperm(N, device=dev, generator=g)
            i = order[(s % per) * B:(s % per + 1) * B]; loss = ((fwd(p, X[rows[i]].float()) - T[:, i])**2).mean(1); gr = torch.autograd.grad(loss.sum(), p); s += 1
            with torch.no_grad():
                nrm = sum((q**2).flatten(1).sum(1) for q in gr)**.5; clip = (1 / nrm.clamp_min(1e-9)).clamp_max(1)[:, None, None]; rate = (lr * min(1, s / 100) * max(.02, 1 - s / steps))[:, None, None]
                for q, gg, mm, vv in zip(p, gr, m, v):
                    gg = gg * clip; mm.lerp_(gg, .1); vv.lerp_(gg * gg, .001); q.mul_(1 - .01 * rate).sub_(rate * (mm / (1 - .9**s)) / ((vv / (1 - .999**s)).sqrt() + 1e-8))
                if s % every == 0:
                    mse = ((predict(p, va) - Y[va])**2).mean(1); ok = mse < best; best = torch.where(ok, mse, best); when[ok] = s / per
                    for q, b in zip(p, bp): b[ok] = q[ok]
        P = predict(bp, te); P = P - P.mean(1, keepdim=True)
        for j, k in enumerate(KS):  # the better learning rate by validation
            c = 2 * j + int(best[2 * j + 1] < best[2 * j]); cells.append((N, k, dr, float(lr[c]), float(when[c]))); pc = P[c:c+1]
            sh.append(float(share(pc, torch.ones(1, len(te), device=dev)))); boot.append(share(pc, W)[0].cpu().numpy()); tb.append(top5(pc[0]).cpu().numpy()); top.append(float(yt[pc[0].argsort(descending=True)[:len(te) // 20]].mean()))
        say(f"N {N} draw {dr}", " ".join(f"K{c[1]}: {100 * x:.2f}% (lr {c[3]:g}, ep {c[4]:.2f}, top5 {100 * t:+.2f})" for c, x, t in zip(cells[-len(KS):], sh[-len(KS):], top[-len(KS):])))
        np.savez(out, cells=np.array(cells), share=np.array(sh), boot=np.array(boot), top=np.array(top), top_boot=np.array(tb))
if len(sys.argv) > 5:  # at equal cost; test games and draws resampled together
    c = np.array(cells); g = np.random.default_rng(0); sh, boot, top, tb = map(np.array, (sh, boot, top, tb)); pick = [g.integers(0, draws, draws) for _ in range(300)]
    def arm(n, k, v, vb): i = np.flatnonzero((c[:, 0] == n) & (c[:, 1] == k)); return v[i].mean(), np.array([vb[i[pick[b]], b].mean() for b in range(300)])
    for n in Ns:
        for nm, v, vb in (("share of the true variance", sh, boot), ("top 5%", top, tb)):
            a, b, e = arm(round(.755 * n), 16, v, vb), arm(n, 8, v, vb), arm(n, 16, v, vb); q = lambda x: "[%+.2f, %+.2f]" % tuple(100 * np.quantile(x, [.025, .975]))
            say(f"N {n} {nm}: K 8 {100 * b[0]:.2f} {q(b[1])}; K 16 at equal cost {100 * a[0]:.2f} {q(a[1])}, minus K 8 {100 * (a[0] - b[0]):+.2f} {q(a[1] - b[1])}; K 16 on the same positions minus K 8 {100 * (e[0] - b[0]):+.2f} {q(e[1] - b[1])}")
say("DONE")
