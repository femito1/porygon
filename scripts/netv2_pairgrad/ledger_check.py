"""independent recomputation of Astra's table: E|g|^2 of one-step policy-gradient estimators at the logits, from the luck ledger"""
import gzip, json, glob, itertools
import numpy as np
rows, game = [], []
for f in sorted(glob.glob("docs/council/sessions/2026-12-14-codex-claude/evidence/ledger/s*.jsonl.gz")):
    cfg = None
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        if r["kind"] == "config": cfg = tuple(int(r[k]) for k in ("own", "foe", "dice"))
        if r["kind"] != "root" or None in r["child"]: continue
        A, B, K = cfg
        x = np.array(r["child"], float).reshape(cfg)
        legal = r["legal"]; pi = np.array(r["pi"]); pi = pi / pi.sum()
        ix = [legal.index(a) for a in r["mine"]]
        e = np.eye(len(pi)) - pi          # row a: d log pi(a) / d logits
        n2 = (e ** 2).sum(1)
        f0, p, v = int(pi.argmax()), pi.max(), r["value"]
        one = np.mean([(x[i] - v) ** 2 * n2[ix[i]] for i in range(A)])
        two, fav, favc, gm = [], [], [], []
        for i, j in itertools.permutations(range(A), 2):
            a, b = ix[i], ix[j]
            # independent dice for the two branches, same opposing move: all pairs of dice
            d2 = np.mean([(x[i, m, k] - x[j, m, l]) ** 2 for m in range(B) for k in range(K) for l in range(K)])
            two.append(d2 / 4 * ((np.eye(len(pi))[a] - np.eye(len(pi))[b]) ** 2).sum())
            fav.append((1 - p) / p * (1 - p) * 0 + ((1 - p) / p * d2 * n2[b] if a == f0 and b != f0 else 0.0))
        # squared true gradient, unbiased from distinct own samples, distinct replies and dice (cross products)
        g = np.array([[(x[i] - x.mean((0,)))[m].mean() for m in range(B)] for i in range(A)])
        gg = [np.mean([(x[i, m].mean() - v) * (x[j, n].mean() - v) for m in range(B) for n in range(B) if m != n]) * (e[ix[i]] @ e[ix[j]]) for i, j in itertools.permutations(range(A), 2)]
        rows.append([one, np.mean(two), np.mean(fav), np.mean(gg), p, r["turn"]]); game.append((f, r["root"].split("r")[0]))
X = np.array(rows); names = {g: i for i, g in enumerate(dict.fromkeys(game))}; gi = np.array([names[g] for g in game])
S = np.zeros((len(names), 4)); np.add.at(S, gi, X[:, :4])
rng = np.random.default_rng(1); W = np.array([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(4000)]) @ S
q = lambda f: f"{f(S.sum(0)):.2f} [{np.percentile([f(w) for w in W], 2.5):.2f}, {np.percentile([f(w) for w in W], 97.5):.2f}]"
print(len(X), "positions", len(names), "battles; mean favourite p", X[:, 4].mean().round(3))
print("two sampled moves     ", q(lambda s: s[0] / s[1]))
print("favourite vs sampled  ", q(lambda s: s[0] / s[2]))
print("  vs average of 2 ord.", q(lambda s: (s[0] / 2 + s[3] / 2) / s[2]))
print("true gradient^2 share ", q(lambda s: s[3] / s[0]))
print("variance only: one/fav", q(lambda s: (s[0] - s[3]) / (s[2] - s[3])))
L = .754
for n in (1, 2, 3):
    w = 1 - L ** (2 * n)
    print(f"pairs over the first {n} decisions, tail left as it is: at most {1/(1-w):.2f}, with 3.34 in the pairs {1/(w/3.34+1-w):.2f}")

# --- how much is left once later turns and the cost of the extra simulation count (2026-12-30)
# Assumptions, not measurements: every turn carries the same noise; pairs over n decisions keep the one-turn factor; the main training's cycle of 12-30 15:54Z (21.8 s: 11.0 s collecting, of it 4.0 s the old opponents, the rest learning).
# An extra branch over n decisions costs n more turns (the training plays about 0.65 turns for each decision it learns from) and 2n - 1 more evaluations of the network (it makes 1); half of the 7.0 s is taken as simulation.
OWN, CYCLE = 7.0, 21.8
extra = lambda n: OWN / 2 * n / 0.65 + OWN / 2 * (2 * n - 1)  # seconds for a branch at every decision
order = np.argsort(X[:, 4])  # positions where the favourite is least certain first: the only thing used to choose, known before anything is simulated
print("branch only where the favourite is least certain: share of positions, one-turn factor, then the whole gain and the gain per hour for 1, 2, 3 decisions")
for q in (.1, .2, .3, .5, .75, 1.0):
    k = int(q * len(X)); s = X[order[:k], 2].sum() + X[order[k:], 0].sum(); one = X[:, 0].sum() / s; row = []
    for n in (1, 2, 3):
        w = 1 - L ** (2 * n); whole = 1 / (w / one + 1 - w); row.append(f"{whole:.2f} / {whole / (1 + q * extra(n) / CYCLE):.2f}")
    print(f"  {q:4.0%}  p < {X[order[k - 1], 4]:.2f}   {one:.2f}   " + "   ".join(row))
print("cost of a branch at every decision, times the cycle:", [round(1 + extra(n) / CYCLE, 2) for n in (1, 2, 3)], "; if pairs left no noise at all in their window, gain per hour:", [round(1 / (L ** (2 * n)) / (1 + extra(n) / CYCLE), 2) for n in (1, 2, 3)])
