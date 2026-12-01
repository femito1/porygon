"""K1 repair Stage 0 decisions. Thresholds are K1-REPAIR-PREREG.md. Pure."""
from __future__ import annotations

import math

import numpy as np

N_INV = 400
PRIVATE_MIN = 100
ERROR_SHARE = 0.20
TV_MAX = 1e-6
N_POST = 2000
N_POST_MONS = 1000
NLL_WORSE = 0.01
ECE_MAX = 0.02
P_FLOOR = 1e-12
ECE_BINS = 10


def nll(p: float) -> float:
    return -math.log(max(float(p), P_FLOOR))


def ece(rows: list[tuple[float, bool]], bins: int = ECE_BINS) -> float:
    """Equal-width bins on [0, 1]. Confidence 1 lands in the last bin. Empty bins are skipped."""
    if not rows:
        return float("nan")
    counts = [0] * bins
    conf = [0.0] * bins
    hit = [0.0] * bins
    for c, y in rows:
        b = min(bins - 1, max(0, int(float(c) * bins)))
        if float(c) >= 1.0:
            b = bins - 1
        counts[b] += 1
        conf[b] += float(c)
        hit[b] += 1.0 if y else 0.0
    total = float(sum(counts))
    acc = 0.0
    for b in range(bins):
        if not counts[b]:
            continue
        acc += (counts[b] / total) * abs(hit[b] / counts[b] - conf[b] / counts[b])
    return float(acc)


def fingerprint_mass(weights, fps, truth) -> float:
    w = [float(x) for x in weights]
    tot = float(sum(w))
    if tot <= 0.0:
        return 0.0
    return float(sum(wi for wi, fp in zip(w, fps) if fp == truth)) / tot


def mode_call(weights, fps, truth) -> tuple[float, bool, float]:
    """(mass on truth, mode matches truth, mass on the mode). Ties keep the earliest fingerprint."""
    buckets: dict = {}
    order: list = []
    for w, fp in zip(weights, fps):
        if fp not in buckets:
            buckets[fp] = 0.0
            order.append(fp)
        buckets[fp] += float(w)
    tot = float(sum(buckets.values()))
    if tot <= 0.0 or not order:
        return 0.0, False, 0.0
    best = max(order, key=lambda fp: (buckets[fp], -order.index(fp)))
    return buckets.get(truth, 0.0) / tot, best == truth, buckets[best] / tot


def mix_ys(parts: list[tuple[np.ndarray, list]]) -> tuple[np.ndarray, list]:
    """Equal-weight mixture. Each piece is a distribution on its own names. Missing names add 0."""
    if not parts:
        raise ValueError("no strategies to mix")
    names = sorted({str(n) for _y, cols in parts for n in cols})
    acc = np.zeros(len(names), dtype=np.float64)
    index = {n: i for i, n in enumerate(names)}
    for y, cols in parts:
        yy = np.asarray(y, dtype=np.float64).reshape(-1)
        if yy.shape != (len(cols),):
            raise ValueError("strategy length does not match its names")
        for p, name in zip(yy, cols):
            acc[index[str(name)]] += float(p)
    acc /= float(len(parts))
    return acc, names


def aligned_tv(ys, cols, ys0, cols0, pair_tv) -> float:
    """World-index maps. A different index set, or fewer than 2 worlds, is total variation 1."""
    if set(ys) != set(ys0) or len(ys) < 2:
        return 1.0
    return float(max(pair_tv(ys[i], ys0[i], cols[i], cols0[i]) for i in ys))


def max_pair_tv(ys, cols, ys0, cols0, pair_tv) -> float:
    if len(ys) != len(ys0):
        return 1.0
    if not ys:
        return 1.0
    return float(max(pair_tv(a, b, c, d) for a, b, c, d in zip(ys, ys0, cols, cols0)))


def _error_reasons(n: int, errors: int, need: int, what: str) -> list[str]:
    reasons = []
    attempts = n + int(errors)
    if attempts and errors / attempts > ERROR_SHARE:
        reasons.append(f"errors {errors} of {attempts} {what} attempts")
    if n < need:
        reasons.append(f"{n} scored {what}, need {need}")
    return reasons


def invariant_verdict(rows: list[dict], errors: int) -> dict:
    n = len(rows)
    reasons = _error_reasons(n, errors, N_INV, "decisions")
    private = sum(1 for r in rows if int(r.get("n_private") or 0) > 0)
    if n >= N_INV and private < PRIVATE_MIN:
        reasons.append(f"{private} decisions had a mutable bench, need {PRIVATE_MIN}")
    if reasons:
        return {"decision": "FAILED", "reasons": reasons, "n": n, "errors": int(errors), "private": private}
    bad = sum(1 for r in rows if float(r["max_tv"]) > TV_MAX + 1e-15)
    ok = n - bad
    share = ok / n
    line = f"invariant on {ok}/{n} = {share:.4f} (need 1, tv<={TV_MAX:g})"
    return {
        "decision": "PASS" if bad == 0 else "KILL",
        "reasons": [line],
        "n": n,
        "errors": int(errors),
        "private": private,
        "invariant_share": share,
        "n_above": bad,
    }


def posterior_verdict(n: int, errors: int, n_mons: int, nll_q: float, nll_s: float, ece_q: float) -> dict:
    reasons = _error_reasons(n, errors, N_POST, "decisions")
    if n >= N_POST and n_mons < N_POST_MONS:
        reasons.append(f"{n_mons} scored mons, need {N_POST_MONS}")
    if n_mons > 0 and not (math.isfinite(nll_q) and math.isfinite(nll_s)):
        reasons.append("non-finite nll")
    if reasons:
        return {
            "decision": "FAILED", "reasons": reasons, "n": n, "errors": int(errors),
            "n_mons": n_mons, "nll_q": nll_q, "nll_static": nll_s, "ece_q": ece_q,
        }
    if nll_s == 0.0:
        ok_nll = nll_q == 0.0
        rel = 0.0 if ok_nll else math.inf
    else:
        rel = (nll_q - nll_s) / nll_s
        ok_nll = rel <= NLL_WORSE + 1e-12
    ok_ece = float(ece_q) <= ECE_MAX + 1e-12
    reasons = [
        f"posterior nll_q={nll_q:.6f} nll_static={nll_s:.6f} rel={rel:.6f} (need <= {NLL_WORSE})",
        f"ece_q={float(ece_q):.6f} (need <= {ECE_MAX})",
    ]
    return {
        "decision": "PASS" if ok_nll and ok_ece else "KILL",
        "reasons": reasons,
        "n": n,
        "errors": int(errors),
        "n_mons": n_mons,
        "nll_q": nll_q,
        "nll_static": nll_s,
        "rel": rel,
        "ece_q": float(ece_q),
        "pass_nll": ok_nll,
        "pass_ece": ok_ece,
    }


def joint_verdict(inv: dict, post: dict) -> dict:
    ranks = {"FAILED": 2, "KILL": 1, "PASS": 0}
    decision = inv["decision"] if ranks[inv["decision"]] >= ranks[post["decision"]] else post["decision"]
    return {
        "decision": decision,
        "reasons": list(inv["reasons"]) + list(post["reasons"]),
        "invariant": inv,
        "posterior": post,
    }
