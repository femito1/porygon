"""What is ONE try of a dismissed move worth as a lesson, if the critic scores it as PPO does (GAE), against the RARE labels (8 paired continuations to the end)?

  python onetry.py 'trails/roots-*.jsonl'

Rows: roots.py with `ta`, `tb` = the critic's view after every turn of each continuation (last value = the result), rare move drawn uniformly, b drawn from the policy.
One try of move m in world k: A = lambda-return of its trail - v(root). Steps here are turns, in train.py decisions (a forced replacement is its own step there).
Truth is never the same luck as the estimate: signal and covariance are taken between worlds 0-3 and worlds 4-7, averaged over both directions. Intervals: bootstrap over games (one root per game)."""

import glob
import json
import sys

import numpy as np

LAMBDAS = (0.0, 0.5, 0.754, 0.9, 1.0)  # G9q trains with 0.754; 1 = the result alone


def lam_return(t, lam):
    g = t[-1]
    for v in t[-2::-1]:
        g = (1 - lam) * v + lam * g
    return g


def cross(x, y):
    """covariance of the true means of x and y (roots x 8 worlds): halves that share no world"""
    h = lambda z: (z[:, :4].mean(1), z[:, 4:].mean(1))  # noqa: E731
    (x0, x1), (y0, y1) = h(x), h(y)
    c = lambda p, q: ((p - p.mean()) * (q - q.mean())).mean()  # noqa: E731
    return (c(x0, y1) + c(x1, y0)) / 2


def numbers(est, d):
    """est: one-try estimates (n, 8); d: paired difference of results (n, 8)"""
    signal, truth, cov = cross(est, est), cross(d, d), cross(est, d)
    noise = est.var(1, ddof=1).mean()
    one = cov ** 2 / (truth * (signal + noise))  # squared correlation of ONE try with the true difference
    eight = truth / (truth + d.var(1, ddof=1).mean() / 8)  # of the present label
    return {"mean": est.mean() - d.mean(), "sd noise": noise ** .5, "sd signal": max(signal, 0) ** .5, "sd truth": truth ** .5, "corr of true means": cov / (signal * truth) ** .5,
            "slope truth on true mean": cov / signal, "r2 one try": one, "r2 8-pair label": eight, "tries worth one label": (eight / (1 - eight)) / (one / (1 - one))}


def main():
    rows = [r for f in sorted(glob.glob(sys.argv[1])) for line in open(f) if line.endswith("\n") for r in [json.loads(line)] if r["kind"] == "root" and len(r["ra"]) == 8]
    v = np.array([r["v"] for r in rows])
    ra, rb = (np.array([r[k] for r in rows]) for k in ("ra", "rb"))
    d = ra - rb
    n = len(rows)
    gen = np.random.default_rng(1)
    draws = [gen.integers(n, size=n) for _ in range(400)]
    print(f"{n} roots; true mean of rare minus policy move {d.mean():+.4f}; critic at the root minus result of b {v.mean() - rb.mean():+.4f}")
    for lam in LAMBDAS:
        a, b = (np.array([[lam_return(t, lam) for t in r[k]] for r in rows]) for k in ("ta", "tb"))
        for name, est in (("rare move against v(root)", a - v[:, None]), ("rare move against one try of b", a - b)):
            got = numbers(est, d)
            boot = [numbers(est[i], d[i]) for i in draws]
            print(f"lambda {lam} {name}: " + "; ".join(f"{k} {x:.3f} [{np.nanpercentile([o[k] for o in boot], 2.5):.3f}, {np.nanpercentile([o[k] for o in boot], 97.5):.3f}]" for k, x in got.items()))
        # who wins the pick: the true worth (other worlds) of the 5% of roots with the highest ONE try
        one, rest = (a - v[:, None])[:, 0], d[:, 1:].mean(1)
        top = np.argsort(-one)[: max(1, n // 20)]
        print(f"   top 5% by one try: truly {rest[top].mean():+.4f} +- {rest[top].std(ddof=1) / len(top) ** .5:.4f}; top 5% by 7 results of other worlds: {d[:, 0][np.argsort(-rest)[:max(1, n // 20)]].mean():+.4f}")


if __name__ == "__main__":
    main()
