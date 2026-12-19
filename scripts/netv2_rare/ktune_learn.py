"""KTUNE step 2b: how much a head learns from N positions with K pairs each (KTUNE-PREREG.md). Many heads are trained side by side on the saved features.
Within a draw all K share positions, batches and first weights, and the pairs of K are the first K of one shuffle, so K is compared like with like.
Two learning rates per head; the rate and the moment to stop are chosen on the validation games. Test: share of the true variance explained, all 8 pairs.
usage: ktune_learn.py FEATS.pt OUT.npz [draws] [N,N,...]"""
import sys, time
import numpy as np, torch
src, out = sys.argv[1:3]; draws = int(sys.argv[3]) if len(sys.argv) > 3 else 12
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time(); say = lambda *x: print(f"{time.time() - t0:6.0f}s", *x, flush=True)
z = torch.load(src, weights_only=False); X = z["x"].to(dev); D = z["D"].to(dev); tr, va, te = (torch.as_tensor(z[k], device=dev) for k in ("tr", "va", "te"))
KS, LRS, B, EP = (1, 2, 4, 8), (1e-3, 2.5e-4), 512, 6; Y = D.mean(1); d = X.shape[-1]; w = d // 4
Ns = [int(n) for n in sys.argv[4].split(",")] if len(sys.argv) > 4 else [len(tr) // 8, len(tr) // 4, len(tr) // 2, len(tr)]
H = len(KS) * len(LRS); kk = torch.tensor([k for k in KS for _ in LRS], device=dev); lr = torch.tensor([x for _ in KS for x in LRS], device=dev)

def fwd(p, x):  # p: one head each [H, ...]; x [B, 2, d] -> [H, B] score of a minus score of b
    h = torch.nn.functional.gelu(torch.matmul(x.reshape(1, -1, d), p[0]) + p[1]); s = (h @ p[2]).reshape(H, -1, 2); return s[..., 0] - s[..., 1]
def predict(p, idx):
    with torch.no_grad(): return torch.cat([fwd(p, X[idx[i:i+2048]].float()) for i in range(0, len(idx), 2048)], 1)

yt = Y[te]; sig = torch.cov(torch.stack([D[te, ::2].mean(1), D[te, 1::2].mean(1)]))[0, 1]; gb = torch.Generator(dev).manual_seed(1)
W = torch.stack([torch.bincount(torch.randint(len(te), (len(te),), device=dev, generator=gb), minlength=len(te)).float() for _ in range(300)])  # bootstrap weights over test games
def share(P, W):  # [m, n], [b, n] -> [m, b]; the same resamples for every head, so differences between K are paired
    W = W / W.sum(1, keepdim=True); mp, my = P @ W.T, W @ yt; c = (P * yt) @ W.T - mp * my; v = (P * P) @ W.T - mp**2; return c * c.abs() / v.clamp_min(1e-12) / sig
cells, sh, boot, top = [], [], [], []
for N in Ns:
    for dr in range(draws):
        g = torch.Generator(dev).manual_seed(1000 * dr + N % 997); rows = tr[torch.randperm(len(tr), device=dev, generator=g)[:N]]
        cum = torch.gather(D[rows], 1, torch.rand(N, 8, device=dev, generator=g).argsort(1)).cumsum(1); T = torch.stack([cum[:, k - 1] / k for k in KS for _ in LRS])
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
            sh.append(float(share(pc, torch.ones(1, len(te), device=dev)))); boot.append(share(pc, W)[0].cpu().numpy()); top.append(float(yt[pc[0].argsort(descending=True)[:len(te) // 20]].mean()))
        say(f"N {N} draw {dr}", " ".join(f"K{c[1]}: {100 * x:.2f}% (lr {c[3]:g}, ep {c[4]:.2f}, top5 {100 * t:+.2f})" for c, x, t in zip(cells[-4:], sh[-4:], top[-4:])))
        np.savez(out, cells=np.array(cells), share=np.array(sh), boot=np.array(boot), top=np.array(top))
say("DONE")
