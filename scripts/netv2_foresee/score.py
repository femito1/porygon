"""PREREG.md: R = ordinary / corrected, each the sum over the 64 pairs of blocks of the squared distance between the two blocks' policy gradients. score.py OUT, once, when all 64 are there"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.netv2_pairgrad.score import PAIRS, same_mean  # noqa: E402


def verdict(d, p):
    """d: [pairs, (ordinary, corrected)] squared distances; p: both estimators mean the same"""
    r = d[:, 0].sum() / d[:, 1].sum()
    w = np.random.default_rng(2).integers(0, len(d), (10000, len(d)))
    lo, hi = np.percentile(d[w, 0].sum(1) / d[w, 1].sum(1), [2.5, 97.5])
    word = "INVALID (the two estimators do not mean the same)" if p < 0.001 else "GO ON: measure the time" if r >= 1.5 and lo > 1 else "CLOSED"
    return f"{word}: R = {r:.3f} [{lo:.3f}, {hi:.3f}]; same mean p = {p:.3f}"


def main(folder):
    files = [Path(folder) / f"pair-{k:03d}.npz" for k in range(PAIRS)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"NOT COMPLETE: {len(missing)} of {PAIRS} pairs missing, first {missing[0]}")
    x = [np.load(f) for f in files]
    print(verdict(np.stack([f["dist"] for f in x]), same_mean(np.concatenate([f["sketch"][:, 1] - f["sketch"][:, 0] for f in x]))))
    a, b, w, u = (np.concatenate([f[k].reshape(-1) for f in x]).astype(np.float64) for k in ("whole", "B", "w", "used"))
    share = lambda k: 1 - (w[k] * (a - b)[k] ** 2).sum() / (w[k] * a[k] ** 2).sum()  # noqa: E731
    print(f"B used at {u.mean():.1%} of {len(u)} decisions; weighted square of the advantage foreseen: {share(u > 0):.1%} there, {share(u >= 0):.1%} of all; {sum(json.loads(str(f['stats']))['seconds'] for f in x) / 3600:.2f} hours of one worker")


if __name__ == "__main__":
    main(sys.argv[1])
