"""python score.py RARE_DIR CONTROL_DIR [PAIRS] : with PAIRS, exactly pairs 0..PAIRS-1 are scored and all must be complete in both arms. the rule of PREREG.md. Both dirs hold spd_h2h shards of the same pairs (same --seed, same pair ids)
against the same opponent, the arm's net as A. Joined by pair id; the seed words must agree; a pair counts only if it is complete in both arms.
Score per pair: A's mean over the two games (win 1, tie or void 0.5). Prints rare - control in points with the 95% interval of the pair differences."""
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    out = {}
    for f in sorted(Path(d).glob("shard-*.jsonl")):
        if f.name.endswith(".part.jsonl"):
            continue
        for line in open(f):
            r = json.loads(line)
            assert r["pair"] not in out, f"pair {r['pair']} twice in {d}"
            out[r["pair"]] = r
    return out


rare, ctrl = load(sys.argv[1]), load(sys.argv[2])
need = int(sys.argv[3]) if len(sys.argv) > 3 else 0
both = sorted(set(rare) & set(ctrl))
if need:  # exactly the registered pairs 0 .. need-1, complete in both arms
    missing = [p for p in range(need) if p not in rare or p not in ctrl]
    both = list(range(need)) if not missing else both
for p in both:
    assert rare[p]["seed"] == ctrl[p]["seed"] and rare[p]["team_seed"] == ctrl[p]["team_seed"], f"pair {p}: different seeds"
void = sum(g["void"] for p in both for r in (rare[p], ctrl[p]) for g in r["games"])
d = np.array([rare[p]["score"] - ctrl[p]["score"] for p in both]) * 100
a, c = np.mean([rare[p]["score"] for p in both]) * 100, np.mean([ctrl[p]["score"] for p in both]) * 100
half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
print(f"pairs {len(both)} (rare {len(rare)}, control {len(ctrl)}), void games {void}")
print(f"rare {a:.2f}, control {c:.2f}; rare - control {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] points")
if need and missing:
    print(f"NOT COMPLETE: {len(missing)} of the registered pairs 0..{need - 1} missing in an arm; no verdict")
elif d.mean() - half > 0 and d.mean() >= 1:
    print("PASS")
elif d.mean() + half < 1:
    print("FUTILE")
else:
    print("OPEN")
