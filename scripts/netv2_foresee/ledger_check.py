"""Independent recomputation of Codex astra's table of 2026-12-30 16:34Z (DECISION-8.md): how much of the one-turn squared policy gradient at the logits a PERFECT predictor could remove that sees the true position, with or without the opponent's choice.
Records: the luck ledger (1,265 positions; own moves drawn from the policy x opposing replies x dice). Squares of conditional means are products of two independently drawn own moves, never the square of one noisy mean."""
import glob
import gzip
import json

import numpy as np

rows, game = [], []
for f in sorted(glob.glob("docs/council/sessions/2026-12-14-codex-claude/evidence/ledger/s*.jsonl.gz")):
    cfg = None
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        if r["kind"] == "config":
            cfg = tuple(int(r[k]) for k in ("own", "foe", "dice"))
        if r["kind"] != "root" or None in r["child"]:
            continue
        A, B, K = cfg
        x = np.array(r["child"], float).reshape(cfg) - r["value"]
        pi = np.array(r["pi"]); pi = pi / pi.sum()
        a = [r["legal"].index(m) for m in r["mine"]]
        w = (1 - 2 * pi + (pi ** 2).sum())[a]; W = 1 - (pi ** 2).sum()  # squared length of d log pi(a) / d logits, and its mean over the policy
        q = x.mean(2)                          # own move x reply, over the dice
        same = ~np.eye(A, dtype=bool)          # two different draws of the own move
        def pair(left, right, replies):        # mean of left_i(m) right_j(n), i != j, and m = n (the predictor sees the reply) or m != n (it does not)
            z = np.einsum("im,jn->ijmn", left, right)[same]
            k = np.eye(B, dtype=bool) if replies else ~np.eye(B, dtype=bool)
            return z[:, k].mean() if k.any() else np.nan
        out = [(w[:, None, None] * x ** 2).mean()]
        for replies in (False, True):
            out += [2 * pair(w[:, None] * q, q, replies) - W * pair(q, q, replies), pair(w[:, None] * q, w[:, None] * q, replies) / W if W > 1e-9 else 0.0]
        rows.append(out); game.append((f, r["root"].split("r")[0]))
X = np.array(rows); names = {g: i for i, g in enumerate(dict.fromkeys(game))}; gi = np.array([names[g] for g in game])
S = np.zeros((len(names), X.shape[1])); np.add.at(S, gi, X)
rng = np.random.default_rng(1); W = np.array([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(4000)]) @ S
print(len(X), "positions,", len(names), "battles, configuration", cfg)
L = 0.754 * 0.9999
for k, name in ((1, "true position, ordinary prediction"), (3, "true position and opposing choice, ordinary"), (2, "true position, gradient-weighted"), (4, "true position and opposing choice, gradient-weighted")):
    s, lo, hi = S[:, k].sum() / S[:, 0].sum(), *np.percentile(W[:, k] / W[:, 0], [2.5, 97.5])
    print(f"{name:52s} {s:.1%} [{lo:.1%}, {hi:.1%}]   if only this turn's noise shrinks (43% of the whole at equal noise a turn): R = {1 / (1 - (1 - L ** 2) * s):.2f}")
