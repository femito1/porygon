"""run.py OUT.json TRAINER-ARGS... : the second number of PREREG.md. The trainer (porygon.v2.train) with branches in every second or third update: WARM updates to warm up, then GROUPS groups A-B-B-A, one update each letter (A ordinary, B with pairs). An update's seconds run from before the actor's refresh to the end of its learning, as in the training's own speed trial (porygon.v2.fastpool.Trial, whose place ABBA takes): collecting, the opponents' networks, branches, all passes of learning; no checkpoint, no evaluation.
run.py --score PAIRS-DIR TIME.json : R, C and E = R / C with the verdict, once, when all updates are there."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from scripts.netv2_pairgrad.timing import pairs

WARM, GROUPS = 4, 8


class ABBA:
    def __init__(self, on, out, log, device):
        self.parts, self.out, self.rows = on, Path(out), []

    def now(self):
        i = len(self.rows)
        pairs.PairCollector.on = bool(i % 2) if i < WARM else (i - WARM) % 4 in (1, 2)
        return self.parts

    def add(self, decisions, seconds, st):
        self.rows.append({"on": pairs.PairCollector.on, "decisions": int(decisions), "seconds": float(seconds),
                          **{k: float(st.get(f"perf/{k}", 0.0)) for k in ("col_pair_branches", "col_pair_void", "col_pair_s", "col_opp_s", "col_fwd_s", "col_poll_s", "fastenv_drain_s", "worker_restarts")},
                          "pg": float(st.get("loss/pg", 0.0)), "clip": float(st.get("loss/clip", 0.0))})
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows, indent=0))
        tmp.replace(self.out)
        return None


def groups(path):
    """[group, (seconds for a decision without, with pairs)]"""
    rows = json.loads(Path(path).read_text())
    if len(rows) != WARM + 4 * GROUPS:
        sys.exit(f"NOT COMPLETE: {len(rows)} of {WARM + 4 * GROUPS} updates")
    x = np.zeros((GROUPS, 2, 2))
    for i, r in enumerate(rows[WARM:]):
        assert r["on"] == (i % 4 in (1, 2))
        x[i // 4, int(r["on"])] += r["seconds"], r["decisions"]
    return x[..., 0] / x[..., 1]


def verdict(d, t):
    """d: [pairs of blocks, (ordinary, paired)] squared distances; t: groups()"""
    r, c = d[:, 0].sum() / d[:, 1].sum(), t[:, 1].sum() / t[:, 0].sum()
    g = np.random.default_rng(3)
    a, b = g.integers(0, len(d), (10000, len(d))), g.integers(0, len(t), (10000, len(t)))
    cs = t[b, 1].sum(1) / t[b, 0].sum(1)
    es = d[a, 0].sum(1) / d[a, 1].sum(1) / cs
    q = lambda x: "[{:.3f}, {:.3f}]".format(*np.percentile(x, [2.5, 97.5]))  # noqa: E731
    word = "ADVANCE" if r / c >= 1.5 and np.percentile(es, 2.5) > 1 else "CLOSED"
    return f"{word}: E = R / C = {r / c:.3f} {q(es)}; R = {r:.3f}, C = {c:.3f} {q(cs)}", r / c


def main():
    if sys.argv[1] == "--score":
        d = np.stack([np.load(Path(sys.argv[2]) / f"pair-{k:03d}.npz")["dist"] for k in range(64)])
        print(verdict(d, groups(sys.argv[3]))[0])
        return
    out, args = sys.argv[1], sys.argv[2:]
    import porygon.v2.fastpool as fastpool
    import porygon.v2.train as train
    pairs.install()
    fastpool.Trial = ABBA
    train.main([*args, "--opp-fast", "all", "--opp-fast-trial", out, "--max-updates", os.environ.get("PAIR_UPDATES") or str(WARM + 4 * GROUPS)])  # PAIR_UPDATES: only for a trial run


if __name__ == "__main__":
    main()
