"""K2 Stage 0 decision. The thresholds are the pre-registration; this file is hashed into it."""
from __future__ import annotations

import math

import numpy as np

MICRO = 2048
ROLLOUT_N = 40960
BATCHES = (4096, 8192, 16384, 32768)
REF_BATCH = 4096
MAX_GRAD_NORM = 0.5
PROJ_DIM = 4096
SEED = 8281101
# 1.7 and 4 from the portfolio, each raised 10% because MSE and cosine are computed after the projection.
MSE_RATIO_8192 = 1.87
MSE_RATIO_32768 = 4.4
COH_LIFT = 0.005
COH_32768 = 0.025
CLIP_COEF_8192 = 0.50
CLIP_SHARE_8192 = 0.80
CLIP_COEF_32768 = 0.60
CLIP_SHARE_32768 = 0.70


def full_batch_count(n: int, batch: int) -> int:
    if batch <= 0:
        raise ValueError(batch)
    return n // batch


def clip_coef(tot_norm: float, max_grad_norm: float = MAX_GRAD_NORM) -> float:
    return min(1.0, max_grad_norm / (float(tot_norm) + 1e-6))


def median(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    ys = sorted(float(x) for x in xs)
    m = len(ys) // 2
    if len(ys) % 2:
        return ys[m]
    return 0.5 * (ys[m - 1] + ys[m])


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def _finite(xs) -> list[float]:
    out = []
    for x in xs or []:
        v = float(x)
        if math.isfinite(v):
            out.append(v)
    return out


def summarize(payload: dict) -> dict:
    rolls = payload["rollouts"]
    by = {}
    for b in BATCHES:
        key = str(b)
        ratios, norms, pairs = [], [], []
        used = 0
        n_batches = 0
        for ro in rolls:
            cell = ro.get(key) or {}
            mse = _finite(cell.get("mse"))
            n_batches += len(_finite(cell.get("tot_norm")))
            norms.extend(_finite(cell.get("tot_norm")))
            if b != 32768:
                pairs.extend(_finite(cell.get("pair_cos")))
            if b != REF_BATCH:
                base = _finite((ro.get(str(REF_BATCH)) or {}).get("mse"))
                if mse and base and median(base) > 0.0 and median(mse) > 0.0:
                    ratios.append(median(base) / median(mse))
                    used += 1
        if b == 32768:
            pairs = _finite(payload.get("cross_pair_cos_32768"))
        coefs = [clip_coef(v) for v in norms]
        by[key] = {
            "mse_ratio_med": median(ratios) if b != REF_BATCH else float("nan"),
            "n_ratio_rollouts": used if b != REF_BATCH else len(rolls),
            "pair_cos_med": median(pairs),
            "n_pairs": len(pairs),
            "clip_coef_med": median(coefs),
            "clip_share": (sum(c < 1.0 for c in coefs) / len(coefs)) if coefs else float("nan"),
            "n_batches": n_batches,
        }
    ref_norms = _finite(payload.get("ref_norms"))
    return {"by_batch": by, "n_rollouts": len(rolls), "ref_norm_med": median(ref_norms), "n_refs": len(ref_norms)}


def _arm_8192(by: dict) -> tuple[bool, str]:
    s, base = by["8192"], by["4096"]
    if not s["mse_ratio_med"] >= MSE_RATIO_8192:
        return False, f"8192: MSE ratio {s['mse_ratio_med']:.4g} < {MSE_RATIO_8192}"
    if not s["pair_cos_med"] >= base["pair_cos_med"] + COH_LIFT:
        return False, (
            f"8192: half-cosine {s['pair_cos_med']:.4g} < 4096 half-cosine {base['pair_cos_med']:.4g} + {COH_LIFT}"
        )
    if not (s["clip_share"] <= CLIP_SHARE_8192 or s["clip_coef_med"] >= CLIP_COEF_8192):
        return False, f"8192: clip share {s['clip_share']:.3f}, median coef {s['clip_coef_med']:.3f}"
    return True, "8192 passes"


def _arm_32768(by: dict) -> tuple[bool, str]:
    s = by["32768"]
    if not s["mse_ratio_med"] >= MSE_RATIO_32768:
        return False, f"32768: MSE ratio {s['mse_ratio_med']:.4g} < {MSE_RATIO_32768}"
    if not s["pair_cos_med"] >= COH_32768:
        return False, f"32768: cross-rollout cosine {s['pair_cos_med']:.4g} < {COH_32768}"
    if not (s["clip_share"] <= CLIP_SHARE_32768 or s["clip_coef_med"] >= CLIP_COEF_32768):
        return False, f"32768: clip share {s['clip_share']:.3f}, median coef {s['clip_coef_med']:.3f}"
    return True, "32768 passes"


def verdict(payload: dict) -> dict:
    summary = summarize(payload)
    by = summary["by_batch"]
    reasons: list[str] = []
    if summary["n_rollouts"] < 8:
        reasons.append(f"{summary['n_rollouts']} rollouts, need 8")
    if summary["n_refs"] < 8 or not summary["ref_norm_med"] > 1e-8:
        reasons.append(f"leave-one-out reference norm median {summary['ref_norm_med']} is not resolved")
    for b, need_pairs in (("4096", 16), ("8192", 16), ("32768", 15)):
        cell = by[b]
        if cell["n_batches"] < 8:
            reasons.append(f"{b}: {cell['n_batches']} batches, need 8")
        if cell["n_pairs"] < need_pairs:
            reasons.append(f"{b}: {cell['n_pairs']} pairs, need {need_pairs}")
        for k in ("pair_cos_med", "clip_coef_med", "clip_share"):
            if not math.isfinite(cell[k]):
                reasons.append(f"{b}: {k} is not finite")
        if b != "4096":
            if cell["n_ratio_rollouts"] < 6:
                reasons.append(f"{b}: {cell['n_ratio_rollouts']} rollouts with an MSE ratio, need 6")
            if not math.isfinite(cell["mse_ratio_med"]):
                reasons.append(f"{b}: MSE ratio is not finite")
    if reasons:
        return {"decision": "FAILED", "reasons": reasons, "summary": summary, "pass_8192": False, "pass_32768": False}
    ok8, why8 = _arm_8192(by)
    ok32, why32 = _arm_32768(by)
    if ok8 and ok32:
        if by["32768"]["pair_cos_med"] >= by["8192"]["pair_cos_med"] and by["32768"]["clip_share"] <= by["8192"]["clip_share"]:
            decision = "PASS-32768"
        else:
            decision = "PASS-8192"
    elif ok32:
        decision = "PASS-32768"
    elif ok8:
        decision = "PASS-8192"
    else:
        decision = "KILL"
    return {
        "decision": decision,
        "reasons": [why8, why32],
        "summary": summary,
        "pass_8192": ok8,
        "pass_32768": ok32,
    }
