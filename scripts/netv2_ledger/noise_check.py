"""Label noise of the distillation targets: the same roots searched twice with independent worlds, replies and dice
(labels.py --salt). python noise_check.py A.npz B.npz (NOISE-PREREG.md)."""
import json
import sys

import numpy as np
from scripts.netv2_ledger.distill import targets


def rows(path):
    d = np.load(path)
    out = {}
    for r in range(len(d["game"])):
        m = d["menu"][r][d["menu"][r] >= 0]
        key = (int(d["game"][r]), int(d["turn"][r]), tuple(int(x) for x in m), tuple(np.round(d["prior"][r][m], 3)))
        out.setdefault(key, []).append((d["prior"][r], d["menu"][r], d["q"][r]))
    return {k: v[0] for k, v in out.items() if len(v) == 1}, len(d["game"])


a, na = rows(sys.argv[1])
b, nb = rows(sys.argv[2])
keys = sorted(set(a) & set(b))
adv_a, adv_b, gap_a, gap_b, agree, agree_moved = [], [], [], [], [], []
P, M, QA, QB = [], [], [], []
for k in keys:
    (pa, ma, qa), (_, _, qb) = a[k], b[k]
    n = int((ma >= 0).sum())
    qa, qb = qa[:n].astype(float), qb[:n].astype(float)
    adv_a += list(qa - qa.mean())
    adv_b += list(qb - qb.mean())
    gap_a.append(qa.max() - qa.min())
    agree.append(qa.argmax() == qb.argmax())
    prior_best = int(np.argmax(pa[ma[:n]]))
    if qa.argmax() != prior_best:
        agree_moved.append(qb.argmax() == qa.argmax())
    P.append(pa); M.append(ma); QA.append(np.pad(qa, (0, len(ma) - n), constant_values=np.nan)); QB.append(np.pad(qb, (0, len(ma) - n), constant_values=np.nan))
P, M, QA, QB = map(np.stack, (P, M, QA, QB))
r = float(np.corrcoef(adv_a, adv_b)[0, 1])
out = {"roots_a": na, "roots_b": nb, "matched": len(keys), "advantage_corr": round(r, 4),
       "argmax_agree": round(float(np.mean(agree)), 4), "argmax_agree_when_search_moves": round(float(np.mean(agree_moved)), 4),
       "mean_q_gap": round(float(np.mean(gap_a)), 4), "match_rate": round(len(keys) / max(na, nb), 4),
       "worlds_for_reliability_0.8": round(16 * 4 * (1 - r) / r, 1) if r > 0 else None}
for beta in (0.02, 0.05):
    ta, tb = targets(P, M, QA, beta), targets(P, M, QB, beta)
    moved = 0.5 * np.abs(ta - P / P.sum(1, keepdims=True)).sum(1).mean()
    between = 0.5 * np.abs(ta - tb).sum(1).mean()
    out[f"beta{beta}"] = {"tv_target_prior": round(float(moved), 4), "tv_between_runs": round(float(between), 4),
                          "ratio": round(float(between / moved), 4)}
print(json.dumps(out, indent=1))
