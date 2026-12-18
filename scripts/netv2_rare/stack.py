"""Does the network's prediction add to the search numbers? Linear stack fitted on the validation games (never trained on), read on the test games.
usage: stack.py LABELS_GLOB UNIFORM_GLOB S.pt learn.json"""
import sys
src = open(sys.argv[0].replace("stack.py", "learn.py")).read().split('variant("head only"')[0]
exec(src)
sr, _ = ridge(list(range(10))); d = out.replace(".json", "-%s.pt"); preds = {"search": sr}
for part in ("head", "last", "all"):
    ck = torch.load(d % part, map_location=dev); net = load(snet, dev); net.load_state_dict(ck["net"]); hd = copy.deepcopy(net.policy_head); hd.load_state_dict(ck["head"])
    z = np.zeros(len(G)); i = np.concatenate([va, te]); i.sort(); z[i] = predict(net, hd, P, i); preds[part] = z
def stack(names):
    A = np.column_stack([np.ones(len(G)), *[preds[n] for n in names]]); w = np.linalg.lstsq(A[va], Y[va], rcond=None)[0]
    say("+".join(names), "weights", np.round(w, 3).tolist()); return A @ w
for names in (["search"], ["head"], ["last"], ["all"], ["search", "last"], ["search", "all"], ["search", "head", "last", "all"]):
    report("+".join(names) + " | test", stack(names)[te], Y[te], H[te], F[te, 5])
# paired bootstrap by game of the share's difference: both minus search alone
a, b = stack(["search"])[te], stack(["search", "head", "last", "all"])[te]; y = Y[te]; g = np.unique(G[te], return_inverse=True)[1]; n = g.max() + 1
sse = np.bincount(g, (y - a)**2 - (y - b)**2, n); r = np.random.default_rng(1); sig = np.cov(H[te][:, 0], H[te][:, 1])[0, 1]
bs = [sse[r.integers(0, n, n)].sum() / len(y) / sig for _ in range(2000)]
say("extra share of the signal from adding the network", round(sse.sum() / len(y) / sig, 4), np.quantile(bs, [.025, .975]).round(4).tolist()); say("DONE")
