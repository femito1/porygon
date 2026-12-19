"""CAUSE-PREREG.md, test A: is every searched move a lesson? Last block of S and a new head, trained on Delta and on the candidate search's scores.
usage (from the RARE code folder, learn.py beside this file): lessons.py LABELS_GLOB UNIFORM_GLOB S.pt OUT.json"""
import sys
from pathlib import Path
src = (Path(__file__).parent / "learn.py").read_text().split("res = {}")[0]
old = "halves[i] = d[::2].mean(), d[1::2].mean()"
assert src.count(old) == 1
Q = {}
exec(src.replace(old, old + "; Q.setdefault(f\"{seed}:{r['id']}\", (r['v'], {int(k): x for k, x in (r.get('q') or {}).items()}))"))  # the main set is read first, as in ktune_feats.py
from porygon.v2.model import TERA_OFFSET
LAM, EPOCHS, B = 0.07, 6, 512  # one Delta has an error of about 0.19, one search score of about 0.05: (0.05 / 0.19)^2 = 0.07
A, b = P.data["rare_a"].astype(int), P.data["rare_b"].astype(int)
qv, qm = np.zeros((len(G), TERA_OFFSET + 4), np.float32), np.zeros((len(G), TERA_OFFSET + 4), np.float32)
for i, g in enumerate(G):
    v, q = Q[g]
    for x, z in q.items(): qv[i, x], qm[i, x] = z - v, 1
assert (qm[np.arange(len(G)), A] == 1).all()
only = np.zeros_like(qm); only[np.arange(len(G)), A] = 1
say(f"searched moves a position {qm.sum(1).mean():.2f}; sd of the scores between positions and moves {qv[qm > 0].std():.3f}")
quarter = tr[np.array([int(hashlib.sha256(("quarter" + g).encode()).hexdigest()[:8], 16) / 2**32 < .25 for g in G[tr]])]


def full(net, hd, bt):
    grab = {}; hk = net.policy_head.register_forward_pre_hook(lambda m, a: grab.update(x=a[0]))
    with torch.autocast("cuda", dtype=torch.bfloat16): net({k: v for k, v in bt.items() if not k.startswith("rare_")}, aux=False); s = hd(grab["x"]).squeeze(-1)
    hk.remove(); s = s.float(); f = torch.zeros(len(s), TERA_OFFSET + 4, device=dev); f[:, :10] = s[:, :10]; f[:, TERA_OFFSET:] = s[:, 10:14]
    return f


def loss(net, hd, idx, mask):
    f = full(net, hd, batch_to_tensors(P.rows(idx), dev)); r = torch.arange(len(idx), device=dev)
    d = f[r, torch.as_tensor(A[idx], device=dev)] - f[r, torch.as_tensor(b[idx], device=dev)]
    l = ((d - torch.as_tensor(Y[idx], device=dev).float()) ** 2).mean()
    if mask is None: return l, d
    m, q = (torch.as_tensor(z[idx], device=dev) for z in (mask, qv))
    return LAM * l + (((f - q) ** 2 * m).sum(1) / m.sum(1)).mean(), d


def run(name, games, mask, seed):
    torch.manual_seed(seed); net = load(snet, dev); hd = copy.deepcopy(net.policy_head)
    for m in hd.modules():
        if isinstance(m, torch.nn.Linear): torch.nn.init.xavier_uniform_(m.weight); m.bias is not None and torch.nn.init.zeros_(m.bias)
    torch.nn.init.zeros_([m for m in hd.modules() if isinstance(m, torch.nn.Linear)][-1].weight)
    for p in net.parameters(): p.requires_grad_(False)
    tp = [*net.blocks[-1].parameters(), *net.norm.parameters()]
    for p in tp: p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": hd.parameters(), "lr": 5e-4}, {"params": tp, "lr": 1e-4}], weight_decay=0.01)
    ep = EPOCHS * (2 if len(games) < len(tr) else 1); steps = ep * (len(games) // B); rng = np.random.default_rng(seed); s = 0; best = (np.inf, None, 0); order = []
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.02, 1 - s / steps))
    def val():  # the same for every arm: squared error on Delta
        net.eval(); hd.eval()
        with torch.no_grad(): return float(np.average([loss(net, hd, va[i:i+1024], None)[0].item() for i in range(0, len(va), 1024)], weights=[len(va[i:i+1024]) for i in range(0, len(va), 1024)]))
    while s < steps:
        if len(order) < B: order = rng.permutation(games)
        idx, order = np.sort(order[:B]), order[B:]
        net.train(); hd.train(); l, _ = loss(net, hd, idx, mask); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_([*hd.parameters(), *tp], 1.0); opt.step(); sch.step(); s += 1
        if s % (len(games) // B // 2) == 0:
            w = val(); say(f"{name} seed {seed} epoch {s * B / len(games):.1f} val {w:.5f} last batch {l.item():.5f}")
            if w < best[0]: best = (w, copy.deepcopy((net.state_dict(), hd.state_dict())), s * B / len(games))
    net.load_state_dict(best[1][0]); hd.load_state_dict(best[1][1]); net.eval(); hd.eval()
    with torch.no_grad():
        f = torch.cat([full(net, hd, batch_to_tensors(P.rows(te[i:i+1024]), dev)).cpu() for i in range(0, len(te), 1024)]).numpy().astype(float)
    r = np.arange(len(te)); p = f[r, A[te]] - f[r, b[te]]; mq = qm[te] > 0
    o = report(f"{name} seed {seed} | test", p, Y[te], H[te], F[te, 5]); o |= {"epoch": best[2], "lessons": int(len(games)), "share of the search scores explained": float(1 - ((f - qv[te])[mq] ** 2).mean() / qv[te][mq].var())}
    say("   search scores explained on new games", round(o["share of the search scores explained"], 4)); preds[f"{name}-{seed}"] = p; return o


res, preds = {}, {"te": te, "games": G[te], "Y": Y[te], "lead": F[te, 6]}
report("the search's own lead | test", F[te, 6], Y[te], H[te], F[te, 5])
for seed in (0, 1):
    for name, games, mask in (("delta", tr, None), ("one", tr, only), ("all", tr, qm), ("all4", quarter, qm)):
        res[f"{name}-{seed}"] = run(name, games, mask, seed); json.dump(res, open(out, "w"), indent=1, default=float); np.savez(out.replace(".json", ".npz"), **preds)
n = len(te); g = np.random.default_rng(0); draws = [g.integers(n, size=n) for _ in range(1000)]; y = 100 * Y[te]
top = lambda p, i: y[i][np.argsort(-p[i], kind="stable")[:n // 20]].mean()  # noqa: E731  the selection is repeated in every draw
two = {k: lambda i, k=k: np.mean([top(preds[f"{k}-{s}"], i) for s in (0, 1)]) for k in ("delta", "one", "all", "all4")}; two["search lead"] = lambda i: top(F[te, 6], i)
for k, f in [*two.items(), *[(f"all minus {k}", lambda i, k=k: two["all"](i) - two[k](i)) for k in ("delta", "one", "all4")]]:
    bs = [f(i) for i in draws]; say(f"top 5%, two seeds: {k}: truly {f(np.arange(n)):+.2f} [{np.quantile(bs, .025):+.2f}, {np.quantile(bs, .975):+.2f}] points")
say("DONE")
