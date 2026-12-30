"""Stage 1, first number (PREREG.md): R = ordinary / paired, each the sum over the 64 pairs of blocks of the squared distance between the two blocks' full policy gradients. score.py DIR"""
import json
import sys
from pathlib import Path

import numpy as np

PAIRS = 64


def same_mean(h, draws=4000, seed=1):
    """p-value that the blocks' differences h (paired - ordinary, as sketches) have mean 0: the sum of all products of two different blocks against random signs"""
    q = h.astype(np.float64) @ h.T
    np.fill_diagonal(q, 0)
    r = np.random.default_rng(seed).choice([-1.0, 1.0], (draws, len(h)))
    return (1 + int((np.einsum("ij,jk,ik->i", r, q, r) >= q.sum()).sum())) / (draws + 1)


def verdict(d, stats, p):
    """d: [pairs, (ordinary, paired)] squared distances"""
    r = d[:, 0].sum() / d[:, 1].sum()
    w = np.random.default_rng(2).integers(0, len(d), (10000, len(d)))
    lo, hi = np.percentile(d[w, 0].sum(1) / d[w, 1].sum(1), [2.5, 97.5])
    why = []
    if stats["replays_same"] < stats["replays"] or not stats["replays"]:
        why.append(f"{stats['replays'] - stats['replays_same']} of {stats['replays']} repeated turns differ from the battle")
    if stats["without"] > 0.01 * stats["selected"]:
        why.append(f"{stats['without']} of {stats['selected']} branches failed")
    if p < 0.001:
        why.append(f"the two estimators do not mean the same (p = {p:.4f})")
    word = "INVALID" if why else "CLOSED" if r < 1.5 else "GO ON: measure the time"
    return f"{word}: R = {r:.3f} [{lo:.3f}, {hi:.3f}]" + (" (" + "; ".join(why) + ")" if why else ""), r


def main(folder):
    files = [Path(folder) / f"pair-{k:03d}.npz" for k in range(PAIRS)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"NOT COMPLETE: {len(missing)} of {PAIRS} pairs missing, first {missing[0]}")
    x = [np.load(f) for f in files]
    stats = {}
    for f in x:
        for k, v in json.loads(str(f["stats"])).items():
            if not isinstance(v, str):
                stats[k] = stats.get(k, 0) + v
    h = np.concatenate([f["sketch"][:, 1] - f["sketch"][:, 0] for f in x])
    p = same_mean(h)
    text, _ = verdict(np.stack([f["dist"] for f in x]), stats, p)
    n = np.concatenate([f["norms"] for f in x]).mean(0)
    d = np.stack([f["dist"] for f in x]).mean(0) / 2
    print(text)
    print(f"{len(files)} pairs of blocks, {stats['decisions']} decisions, {stats['selected'] / stats['decisions']:.1%} selected, {stats['without']} branches failed, {stats['replays_same']} of {stats['replays']} repeated turns the same; same mean p = {p:.3f}")
    print(f"a block's squared gradient: ordinary {n[0]:.4g}, of it noise {d[0]:.4g}; paired {n[1]:.4g}, of it noise {d[1]:.4g}; {stats['seconds'] / 3600:.2f} hours of one worker")


if __name__ == "__main__":
    main(sys.argv[1])
