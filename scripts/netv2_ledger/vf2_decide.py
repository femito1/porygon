"""Verdict of VALUEFIT2 (VALUEFIT2-PREREG.md), on unrounded bounds: SHARDS=64 python vf2_decide.py DIR SHARDS PAIRS"""
import json
import sys

import numpy as np
from compare import load


def diff(a, b, planned, missing=None):
    """a - b over common pairs; with missing=(value for a, value for b), over every planned pair."""
    keys = planned if missing else [k for k in planned if k in a and k in b]
    d = 100 * np.array([a.get(k, missing and missing[0]) - b.get(k, missing and missing[1]) for k in keys])
    half = 1.96 * d.std(ddof=1) / len(d) ** .5
    return {"pairs": len(d), "difference": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "pairs_that_differ": int((d != 0).sum())}


def decide(arms, planned):
    s, o = arms["S"], arms["orig"]
    out = {"planned_pairs": len(planned), "complete_pairs": {k: len(v) for k, v in arms.items()}, "S-orig": diff(s, o, planned),
           "S-orig_worst": diff(s, o, planned, (0., 1.)), "S-orig_best": diff(s, o, planned, (1., 0.)),
           "S-R": diff(s, arms["R"], planned), "S-R_worst": diff(s, arms["R"], planned, (0., 1.)), "R-orig": diff(arms["R"], o, planned)}
    if min(out[k]["ci95"][0] for k in ("S-orig", "S-orig_worst")) > 0:
        out["decision"] = "ADOPT"
    elif max(out[k]["ci95"][1] for k in ("S-orig", "S-orig_best")) < 1.5 and out["S-orig"]["ci95"][0] <= 0:
        out["decision"] = "SHELVE"
    else:
        out["decision"] = "OPEN"
    out["search_specific"] = min(out[k]["ci95"][0] for k in ("S-R", "S-R_worst")) > 0
    return out


if __name__ == "__main__":
    d, shards, pairs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    print(json.dumps(decide({x: load(f"{d}:{x}") for x in ("orig", "S", "R")}, [(k, str(p)) for k in range(shards) for p in range(pairs)]), indent=1))
