"""K1 incumbent-audit decision. Thresholds are the pre-registration."""
from __future__ import annotations

import numpy as np

N_MIN = 400
PRIVATE_MIN = 100
TV_LEVEL = 0.05
TV_SHARE = 0.05
FLIP_SHARE = 0.03
ERROR_SHARE = 0.20


def pair_tv(y, y0, cols, cols0) -> float:
    """Total variation between two mixtures. Align by option name; order may differ.

    Returns 1.0 when the option sets differ, names duplicate, or shapes are unusable.
    """
    c = list(cols)
    c0 = list(cols0)
    if len(c) != len(c0) or set(c) != set(c0) or len(set(c)) != len(c):
        return 1.0
    a = np.asarray(y, dtype=np.float64).reshape(-1)
    b = np.asarray(y0, dtype=np.float64).reshape(-1)
    if a.shape != (len(c),) or b.shape != (len(c0),):
        return 1.0
    b_aligned = np.asarray([b[c0.index(name)] for name in c], dtype=np.float64)
    return 0.5 * float(np.abs(a - b_aligned).sum())


def verdict(rows: list[dict], errors: int) -> dict:
    n = len(rows)
    attempts = n + int(errors)
    reasons = []
    if attempts and errors / attempts > ERROR_SHARE:
        reasons.append(f"errors {errors} of {attempts} attempts")
    if n < N_MIN:
        reasons.append(f"{n} scored decisions, need {N_MIN}")
    private = sum(1 for r in rows if int(r.get("n_private") or 0) > 0)
    if n >= N_MIN and private < PRIVATE_MIN:
        reasons.append(f"{private} decisions had a private bench mon, need {PRIVATE_MIN}")
    if reasons:
        return {"decision": "FAILED", "reasons": reasons, "n": n, "errors": errors, "private": private}
    tv_hit = sum(1 for r in rows if float(r["tv"]) > TV_LEVEL)
    flips = sum(1 for r in rows if r["flip"])
    tv_share = tv_hit / n
    flip_share = flips / n
    ok_tv = tv_share >= TV_SHARE
    ok_flip = flip_share >= FLIP_SHARE
    reasons = [
        f"TV>{TV_LEVEL} on {tv_hit}/{n} = {tv_share:.4f} (need {TV_SHARE})",
        f"root flips {flips}/{n} = {flip_share:.4f} (need {FLIP_SHARE})",
    ]
    decision = "PASS" if ok_tv and ok_flip else "KILL"
    return {"decision": decision, "reasons": reasons, "n": n, "errors": errors, "private": private,
            "tv_share": tv_share, "flip_share": flip_share, "pass_tv": ok_tv, "pass_flip": ok_flip}
