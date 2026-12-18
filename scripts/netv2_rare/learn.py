"""Can the network learn E[delta | position, move] from the RARE labels? A new head (same shape as the policy head, zero at the start) on S, squared error on
delta = h(a) - h(b), trained head only / last block + head / everything. Split by game: 75% train, 5% choose the epoch, 20% test (looked at once per variant);
games of the uniform comparator are kept out of training and are the second test (a rare move nobody's critic picked).
usage: learn.py LABELS_GLOB UNIFORM_GLOB S.pt OUT.json"""
import copy, hashlib, json, re, sys, time
import numpy as np, torch
from porygon.v2 import rare
from porygon.v2.model import batch_to_tensors, load

lab, uni, snet, out = sys.argv[1:5]
dev = torch.device("cuda"); torch.manual_seed(0); t0 = time.time()
say = lambda *x: print(f"{time.time() - t0:7.0f}s", *x, flush=True)

def rows(pattern):
    games = []; rare._held_out = lambda g, f: bool(games.append(g))
    p = rare.PairSet(pattern, 9); say(p.summary()); keep = {g: i for i, g in enumerate(games)}
    n = len(games); f = np.full((n, 10), np.nan); halves = np.zeros((n, 2))
    for path in p.paths:
        with open(path) as fh:
            seed = json.loads(fh.readline())["seed"]
            for line in fh:
                if not line.startswith('{"kind": "root"'): continue
                r = json.loads(re.sub(r'"obs": "[^"]*"', '"obs": 0', line)); i = keep.get(f"{seed}:{r['id']}")
                if i is None or not np.isnan(f[i, 0]) or p.data["rare_a"][i] != r["a"]: continue
                q = sorted((r.get("q") or {}).values()) or [r["v"]]; qa = (r.get("q") or {}).get(str(r["a"]), r["v"])
                f[i] = (r["v"], np.log10(max(r["pa"], 1e-8)), r["pb"], r["turn"], r["a"], r["d0"], qa - r["v"], qa - (r.get("q") or {}).get(str(r["b"]), r["v"]), len(q), qa - (q[-2] if len(q) > 1 else qa))
                d = np.subtract(r["ra"], r["rb"]); halves[i] = d[::2].mean(), d[1::2].mean()
    assert not np.isnan(f).any()
    return p, np.array(games), f, halves

P, G, F, H = rows(lab); U, GU, FU, HU = rows(uni)
h = np.array([int(hashlib.sha256(("learn" + g).encode()).hexdigest()[:8], 16) / 2**32 for g in G]); inuni = np.isin(G, GU)
te, va, tr = np.flatnonzero(h < .20), np.flatnonzero((h >= .20) & (h < .25)), np.flatnonzero((h >= .25) & ~inuni)
Y, YU = P.data["rare_delta"], U.data["rare_delta"]
say(f"train {len(tr)} val {len(va)} test {len(te)} uniform {len(GU)} (in the main set: {inuni.sum()})")
sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -60, 60)))

def report(name, pred, y, hv, d0):
    """share of the signal's variance explained (noise removed), and points per 100 games for one such decision at temperature 0.5"""
    sig = np.cov(hv[:, 0], hv[:, 1])[0, 1]; c = np.cov(pred, y); r2 = c[0, 1]**2 / max(c[0, 0], 1e-12) / sig
    b = np.random.default_rng(0).integers(0, len(y), (200, len(y)))
    bs = [np.cov(pred[i], y[i]) for i in b]; sh = [x[0, 1] * abs(x[0, 1]) / max(x[0, 0], 1e-12) / sig for x in bs]
    top = np.argsort(-pred)[:max(1, len(y) // 20)]
    o = {"share": r2, "share95": np.quantile(sh, [.025, .975]).tolist(), "slope": c[0, 1] / max(c[0, 0], 1e-12), "top5%_delta": float(y[top].mean()), "top5%_se": float(y[top].std() / len(top)**.5), "pred>0": float((pred > 0).mean()), "delta|pred>0.05": float(y[pred > .05].mean()) if (pred > .05).any() else None, "n>0.05": int((pred > .05).sum())}
    for k in (20, 40, 80, 160):
        g = (sg((d0 + k * pred) / .5) - sg(d0 / .5)) * y; o[f"gain_k{k}"] = [100 * g.mean(), 196 * g.std() / len(g)**.5]
    say(name, json.dumps({k: (np.round(v, 4).tolist() if v is not None else None) for k, v in o.items()})); return o

res = {}
def ridge(cols):
    def X(f):
        z = (f[:, cols] - F[tr][:, cols].mean(0)) / F[tr][:, cols].std(0); kn = [np.quantile((F[tr][:, c] - F[tr][:, c].mean()) / F[tr][:, c].std(), np.linspace(.1, .95, 8)) for c in cols]
        a = np.c_[np.ones(len(z)), z, *[np.maximum(z[:, j:j+1] - kn[j], 0) for j in range(len(cols))], *[z[:, j:j+1] * z[:, j:] for j in range(len(cols))]]; return a
    A = X(F[tr]); w = np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ Y[tr]); return X(F) @ w, X(FU) @ w
for name, cols in (("numbers without search", [0, 1, 2, 3, 4, 5]), ("numbers with search", list(range(10)))):
    p, pu = ridge(cols); res[name] = {"test": report(name + " | test", p[te], Y[te], H[te], F[te, 5]), "uniform": report(name + " | uniform", pu, YU, HU, FU[:, 5])}

def scores(net, hd, bt):
    grab = {}
    hk = net.policy_head.register_forward_pre_hook(lambda m, a: grab.update(x=a[0]))
    with torch.autocast("cuda", dtype=torch.bfloat16): net({k: v for k, v in bt.items() if not k.startswith("rare_")}, aux=False); s = hd(grab["x"]).squeeze(-1)
    hk.remove(); s = s.float()  # candidates: 6 mons, 4 moves, 4 tera moves; tera actions start at TERA
    full = torch.zeros(len(s), net.n_actions, device=s.device); full[:, :10] = s[:, :10]
    from porygon.v2.model import TERA_OFFSET
    if net.tera: full[:, TERA_OFFSET:TERA_OFFSET + 4] = s[:, 10:14]
    return full.gather(1, bt["rare_a"].long()[:, None]).squeeze(1) - full.gather(1, bt["rare_b"].long()[:, None]).squeeze(1)

def predict(net, hd, S, idx):
    net.eval(); hd.eval()
    with torch.no_grad(): return torch.cat([scores(net, hd, batch_to_tensors(S.rows(idx[i:i+1024]), dev)) for i in range(0, len(idx), 1024)]).cpu().numpy().astype(float)

def variant(name, part, lr_t, lr_h, epochs):
    torch.manual_seed(0); net = load(snet, dev); hd = copy.deepcopy(net.policy_head)
    for m in hd.modules():
        if isinstance(m, torch.nn.Linear): torch.nn.init.xavier_uniform_(m.weight); m.bias is not None and torch.nn.init.zeros_(m.bias)
    last = [m for m in hd.modules() if isinstance(m, torch.nn.Linear)][-1]; torch.nn.init.zeros_(last.weight)
    for p in net.parameters(): p.requires_grad_(part == "all")
    if part == "last":
        for p in [*net.blocks[-1].parameters(), *net.norm.parameters()]: p.requires_grad_(True)
    tp = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": hd.parameters(), "lr": lr_h}] + ([{"params": tp, "lr": lr_t}] if tp else []), weight_decay=0.01)
    rng = np.random.default_rng(0); B = 512; steps = epochs * (len(tr) // B); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.02, 1 - s / steps))
    best = (np.mean(Y[va]**2), None); s = 0; say(name, f"start: val {best[0]:.5f}"); order = []
    while s < steps:
        if len(order) < B: order = rng.permutation(tr)
        idx, order = np.sort(order[:B]), order[B:]; bt = batch_to_tensors(P.rows(idx), dev)
        loss = ((scores(net, hd, bt) - bt["rare_delta"].float())**2).mean(); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([*hd.parameters(), *tp], 1.0); opt.step(); sch.step(); s += 1
        if s % (len(tr) // B // 2) == 0:
            pv = predict(net, hd, P, va); mv = np.mean((pv - Y[va])**2); pt = predict(net, hd, P, tr[:len(va)]); say(f"{name} epoch {s * B / len(tr):.1f} val {mv:.5f} train {np.mean((pt - Y[tr[:len(va)]])**2):.5f} corr val {np.corrcoef(pv, Y[va])[0, 1]:.4f}")
            if mv < best[0]: best = (mv, copy.deepcopy((net.state_dict(), hd.state_dict())), s * B / len(tr))
    if best[1] is None: say(name, "never better than zero"); return
    net.load_state_dict(best[1][0]); hd.load_state_dict(best[1][1]); say(name, f"chosen epoch {best[2]:.1f}")
    pt, pu = predict(net, hd, P, te), predict(net, hd, U, np.arange(len(GU)))
    res[name] = {"val": float(best[0]), "epoch": best[2], "test": report(name + " | test", pt, Y[te], H[te], F[te, 5]), "uniform": report(name + " | uniform", pu, YU, HU, FU[:, 5])}
    torch.save({"net": best[1][0], "head": best[1][1]}, out.replace(".json", f"-{part}.pt")); json.dump(res, open(out, "w"), indent=1, default=float)

variant("head only", "head", 0, 1e-3, 6)
variant("last block", "last", 1e-4, 5e-4, 6)
variant("everything", "all", 3e-5, 3e-4, 6)
say("DONE")
