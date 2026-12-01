"""K0 decision rules. Pure. See K0-PREREG.md."""
from __future__ import annotations

import math

TAU = 0.02
SLACK = 1e-12
N_MIN = 200
ERROR_SHARE = 0.20
POOL_N = 20
POOL_BAR = 0.70
TARGET_TURN = 8
CLASSES = ("policy", "leaf", "opponent", "uncertainty", "aligned")
LOST = ("policy", "leaf", "opponent")


def argmax_action(actions, values) -> int:
    """Largest value. Ties take the smallest action index."""
    if len(actions) != len(values) or len(actions) == 0:
        raise ValueError("empty action list")
    best = max(range(len(actions)), key=lambda i: (float(values[i]), -int(actions[i])))
    if not math.isfinite(float(values[best])):
        raise ValueError("non-finite value")
    return int(actions[best])


def average_q(per_belief: list) -> tuple[list[int], list[float]]:
    """Mean Q on the actions present in every hypothesis. `per_belief` is (actions, q)."""
    if not per_belief:
        raise ValueError("no hypothesis")
    shared = None
    for actions, _q in per_belief:
        got = {int(a) for a in actions}
        shared = got if shared is None else shared & got
    actions = sorted(shared or ())
    if len(actions) < 2:
        raise ValueError("fewer than 2 shared actions")
    acc = [0.0] * len(actions)
    for common, q in per_belief:
        if len(common) != len(q):
            raise ValueError("q length")
        idx = {int(a): i for i, a in enumerate(common)}
        for j, action in enumerate(actions):
            acc[j] += float(q[idx[action]])
    n = float(len(per_belief))
    return actions, [x / n for x in acc]


def pick_turn(decisions: list[dict], target: int = TARGET_TURN) -> dict | None:
    """The multi-action decision closest to `target`. Ties take the smallest message index."""
    cands = [d for d in decisions if int(d.get("n_legal", 0)) >= 2]
    if not cands:
        return None
    return min(cands, key=lambda d: (abs(int(d["turn"]) - int(target)), int(d["idx"])))


def classify(v_play: float, v_pi: float, v_leaf: float, v_pub: float, tau: float = TAU) -> str:
    """One decision. Ties break policy, then leaf, then opponent, then the logged action."""
    vals = {"pi": float(v_pi), "leaf": float(v_leaf), "pub": float(v_pub), "play": float(v_play)}
    if any(not math.isfinite(v) for v in vals.values()):
        raise ValueError("non-finite value")
    order = ("pi", "leaf", "pub", "play")
    best = max(order, key=lambda name: (vals[name], -order.index(name)))
    gap = vals[best] - vals["play"]
    spread = max(vals.values()) - min(vals.values())
    if gap > tau + SLACK:
        return {"pi": "policy", "leaf": "leaf", "pub": "opponent"}[best]
    if spread <= tau + SLACK:
        return "uncertainty"
    return "aligned"


def wr_frozen_values(text: str) -> list[float]:
    """Numeric wr_frozen tokens, in log order. A dash is a missing rate and is skipped."""
    out = []
    for line in text.splitlines():
        token = _wr_token(line)
        if token is None or token == "-":
            continue
        out.append(float(token))
    return out


def _wr_token(line: str) -> str | None:
    parts = line.split()
    for i, part in enumerate(parts):
        if part == "wr_frozen" and i + 1 < len(parts):
            return parts[i + 1]
    return None


def pool_call(values: list[float], n: int = POOL_N, bar: float = POOL_BAR) -> tuple[str, float] | None:
    """The last `n` rates. None when the log does not have them."""
    if len(values) < n:
        return None
    xs = values[-n:]
    if any(not math.isfinite(x) for x in xs):
        return None
    mean = float(sum(xs) / n)
    label = "TRIVIAL" if mean >= bar - SLACK else "NOT-TRIVIAL"
    return label, mean


def report(n: int, errors: int, counts: dict, pool) -> dict:
    """REPORT, or FAILED when the harness did not measure the question."""
    reasons = []
    total = sum(int(counts.get(name, 0)) for name in CLASSES)
    finite_pool = pool is not None and math.isfinite(pool[1])
    attempts = errors + n
    if attempts and errors / attempts > ERROR_SHARE + SLACK:
        reasons.append(f"errors {errors}/{attempts} exceed 20%")
    if n < N_MIN:
        reasons.append(f"classified {n}, need {N_MIN}")
    if total != n:
        reasons.append(f"class counts sum to {total}, classified {n}")
    if not finite_pool:
        reasons.append("pool line missing")
    lost = sum(int(counts.get(name, 0)) for name in LOST)
    if reasons:
        return {"decision": "FAILED", "reasons": reasons, "n": n, "errors": errors,
                "counts": {name: int(counts.get(name, 0)) for name in CLASSES}, "lost": lost}
    label, mean = pool
    text = [
        f"n={n} errors={errors}",
        f"lost={lost}/{n} policy={counts['policy']} leaf={counts['leaf']} opponent={counts['opponent']} "
        f"uncertainty={counts['uncertainty']} aligned={counts['aligned']}",
        f"pool_mean={mean:.4f} label={label} n_log={POOL_N}",
    ]
    return {"decision": "REPORT", "reasons": text, "n": n, "errors": errors,
            "counts": {name: int(counts[name]) for name in CLASSES}, "lost": lost,
            "pool_mean": mean, "pool_label": label}
