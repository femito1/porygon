"""Label noise of the distillation targets: the same roots of the same games searched twice with independent worlds, replies,
dice and continuations (labels.py --salt 0 and --salt 1, same code). python noise_check.py A.npz B.npz (NOISE-VALUEFIT-PREREG.md)."""
import json
import sys

import numpy as np
from scripts.netv2_ledger.distill import targets


def load(path):
    d = dict(np.load(path))
    obs = [k for k in d if k.startswith("obs_")]
    out = {}
    for r in range(len(d["game"])):
        key = (int(d["game"][r]), int(d["turn"][r]), int(d["side"][r]))
        assert key not in out, f"duplicate root {key}"
        m = d["menu"][r]
        n = int((m >= 0).sum())
        out[key] = {"obs": b"".join(d[k][r].tobytes() for k in obs), "prior": d["prior"][r],
                    "q": dict(zip(m[:n].tolist(), d["q"][r][:n].astype(float).tolist())), "menu": m}
    return out, len(d["game"])


a, na = load(sys.argv[1])
b, nb = load(sys.argv[2])
keys = sorted(set(a) & set(b))
diverged = [k for k in keys if a[k]["obs"] != b[k]["obs"] or set(a[k]["q"]) != set(b[k]["q"])]
keys = [k for k in keys if k not in set(diverged)]
rows = []  # (game, advantage in A, advantage in B) per (root, move), aligned by action id
agree, agree_moved = [], []
for k in keys:
    acts = sorted(a[k]["q"])
    qa = np.array([a[k]["q"][x] for x in acts])
    qb = np.array([b[k]["q"][x] for x in acts])
    rows += [(k[0], x, y) for x, y in zip(qa - qa.mean(), qb - qb.mean())]
    agree.append(qa.argmax() == qb.argmax())
    if acts[int(qa.argmax())] != acts[int(np.argmax(a[k]["prior"][acts]))]:
        agree_moved.append(qa.argmax() == qb.argmax())
if len(keys) < 0.8 * max(na, nb, 1) or len(rows) < 3:
    print(json.dumps({"roots_a": na, "roots_b": nb, "matched": len(keys), "diverged": len(diverged), "verdict": "VOID"}, indent=1))
    sys.exit()
g = np.array([r[0] for r in rows])
x = np.array([r[1] for r in rows])
y = np.array([r[2] for r in rows])
r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
games = np.unique(g)
gen = np.random.default_rng(0)
idx = {gg: np.flatnonzero(g == gg) for gg in games}
boot = []
for _ in range(1000):
    j = np.concatenate([idx[gg] for gg in gen.choice(games, len(games))])
    boot.append(np.corrcoef(x[j], y[j])[0, 1])
out = {"roots_a": na, "roots_b": nb, "matched": len(keys), "diverged": len(diverged), "match_rate": round(len(keys) / max(na, nb), 4),
       "advantage_corr": None if np.isnan(r) else round(r, 4),
       "advantage_corr_ci95_by_game": None if np.isnan(boot).any() else [round(float(q), 4) for q in np.percentile(boot, [2.5, 97.5])],
       "argmax_agree": round(float(np.mean(agree)), 4), "argmax_agree_when_search_moves": round(float(np.mean(agree_moved)), 4) if agree_moved else None,
       "worlds_for_reliability_0.8": round(16 * 4 * (1 - r) / r, 1) if r > 0 else None,
       "verdict": "VOID" if np.isnan(r) else "NOISE-DOMINATED" if r < 0.5 else "RELIABLE" if r >= 0.8 else "MIXED"}
P = np.stack([a[k]["prior"] for k in keys])
M = np.stack([a[k]["menu"] for k in keys])
QA = np.stack([[a[k]["q"].get(int(m), np.nan) for m in a[k]["menu"]] for k in keys])
QB = np.stack([[b[k]["q"].get(int(m), np.nan) for m in a[k]["menu"]] for k in keys])
for beta in (0.02, 0.05):
    ta, tb = targets(P, M, QA, beta), targets(P, M, QB, beta)
    moved = 0.5 * np.abs(ta - P / P.sum(1, keepdims=True)).sum(1).mean()
    between = 0.5 * np.abs(ta - tb).sum(1).mean()
    out[f"beta{beta}"] = {"tv_target_prior": round(float(moved), 4), "tv_between_runs": round(float(between), 4),
                          "ratio": round(float(between / moved), 4) if moved > 0 else None}
print(json.dumps(out, indent=1))
