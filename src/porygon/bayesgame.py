"""Two-sided, finite Bayesian zero-sum matrix games (research only).

The row player knows type z, the column player knows type k. Neither
knows the other's type. A joint prior can correlate the two types. This
module deliberately has no battle-to-information-set adapter: callers
must supply payoff matrices and a prior constructed from legal views.
It is not connected to the production player.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class BayesSolution:
    xs: list[np.ndarray]
    ys: list[np.ndarray]
    value: float
    maximizer_gap: float
    minimizer_gap: float
    exploitability: float
    iterations: int


def _strategy(regrets: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    pos = np.where(allowed, np.maximum(regrets, 0.0), 0.0)
    total = pos.sum(axis=1, keepdims=True)
    uniform = allowed / allowed.sum(axis=1, keepdims=True)
    return np.divide(pos, total, out=uniform.astype(float), where=total > 0)


def solve_joint_types(
    mats: list[list[np.ndarray]],
    weights: np.ndarray | None = None,
    *,
    our_masks: list[np.ndarray] | None = None,
    opp_masks: list[np.ndarray] | None = None,
    iters: int = 10000,
) -> BayesSolution:
    """Solve max_{x_z} min_{y_k} sum_{z,k} p[z,k] x_z' M[z,k] y_k.

    ``mats[z][k]`` has shape (n_z, m_k). An action may be masked by
    the acting player's own type, never by the unobserved opponent type.
    Within a fixed z, row identities and their order must agree over k;
    within a fixed k, column identities and order must agree over z.
    Array shapes alone cannot validate this caller responsibility.
    ``weights`` is a nonnegative joint prior, normalized internally;
    omitted weights give independent uniform types. Zero-mass types
    retain a uniform strategy over their legal actions. Alternating
    regret matching+ with linear averaging approximates the saddle;
    the returned exploitability is computed against exact best replies
    to the returned strategies, in the supplied game's payoff units.
    No assumption is made that game payoffs are calibrated win chances.
    """
    if isinstance(iters, bool) or not isinstance(iters, (int, np.integer)) or iters < 1:
        raise ValueError("iters must be a positive integer")
    z_count = len(mats)
    if not z_count or not len(mats[0]):
        raise ValueError("at least one type per side is required")
    k_count = len(mats[0])
    if any(len(row) != k_count for row in mats):
        raise ValueError("each row type must have every column type")
    arrays = [[np.asarray(a, dtype=float) for a in row] for row in mats]
    if any(a.ndim != 2 or not min(a.shape) or not np.isfinite(a).all()
           for row in arrays for a in row):
        raise ValueError("payoff matrices must be finite, nonempty, and two-dimensional")
    ns = [row[0].shape[0] for row in arrays]
    ms = [arrays[0][k].shape[1] for k in range(k_count)]
    if any(a.shape != (ns[z], ms[k]) for z, row in enumerate(arrays) for k, a in enumerate(row)):
        raise ValueError("action sets must depend only on the acting player's type")
    prior = np.ones((z_count, k_count)) if weights is None else np.asarray(weights, dtype=float)
    if prior.shape != (z_count, k_count) or not np.isfinite(prior).all() or (prior < 0).any():
        raise ValueError("weights must be a finite, nonnegative joint prior")
    scale = prior.max()
    if scale <= 0:
        raise ValueError("weights must have positive mass")
    prior = prior / scale  # avoid overflow when summing large finite weights
    prior /= prior.sum()

    def masks(sizes, supplied):
        if supplied is not None and len(supplied) != len(sizes):
            raise ValueError("one action mask per type is required")
        padded = np.zeros((len(sizes), max(sizes)), dtype=bool)
        for i, n in enumerate(sizes):
            mask = np.ones(n, dtype=bool) if supplied is None else np.asarray(supplied[i])
            if mask.shape != (n,) or not np.isin(mask, [False, True]).all():
                raise ValueError("masks must be boolean vectors matching each type's actions")
            if not mask.any():
                raise ValueError("each type needs at least one legal action")
            padded[i, :n] = mask
        return padded

    legal_x, legal_y = masks(ns, our_masks), masks(ms, opp_masks)
    payoff = np.zeros((z_count, k_count, max(ns), max(ms)))
    for z, row in enumerate(arrays):
        for k, a in enumerate(row):
            payoff[z, k, :ns[z], :ms[k]] = a
    # Conditional payoffs avoid slowing regret updates for rare types.
    marginal_x, marginal_y = prior.sum(1), prior.sum(0)
    px = np.divide(prior, marginal_x[:, None], out=np.zeros_like(prior), where=marginal_x[:, None] > 0)
    py = np.divide(prior, marginal_y[None, :], out=np.zeros_like(prior), where=marginal_y[None, :] > 0)
    rx, ry = np.zeros_like(legal_x, dtype=float), np.zeros_like(legal_y, dtype=float)
    sx, sy = np.zeros_like(rx), np.zeros_like(ry)
    for t in range(1, iters + 1):
        y = _strategy(ry, legal_y)
        x = _strategy(rx, legal_x)
        ux = np.einsum("zk,zknm,km->zn", px, payoff, y)
        rx = np.where(legal_x, np.maximum(rx + ux - (x * ux).sum(1, keepdims=True), 0.0), 0.0)
        x = _strategy(rx, legal_x)
        uy = -np.einsum("zk,zn,zknm->km", py, x, payoff)
        ry = np.where(legal_y, np.maximum(ry + uy - (y * uy).sum(1, keepdims=True), 0.0), 0.0)
        sx += t * x
        sy += t * _strategy(ry, legal_y)
    x, y = sx / sx.sum(1, keepdims=True), sy / sy.sum(1, keepdims=True)
    ux = np.einsum("zk,zknm,km->zn", prior, payoff, y)
    against_x = np.einsum("zk,zn,zknm->km", prior, x, payoff)
    value = float((x * ux).sum())
    best_x = float(np.where(legal_x, ux, -np.inf).max(1).sum())
    best_y = float(np.where(legal_y, against_x, np.inf).min(1).sum())
    gap_x, gap_y = max(0.0, best_x - value), max(0.0, value - best_y)
    return BayesSolution(
        [x[z, :n].copy() for z, n in enumerate(ns)],
        [y[k, :m].copy() for k, m in enumerate(ms)],
        value, gap_x, gap_y, gap_x + gap_y, int(iters),
    )
