"""Verdict of VALUEFIT2 (VALUEFIT2-PREREG.md), on unrounded bounds: SHARDS=64 python vf2_decide.py DIR PLANNED_PAIRS"""
import json
import sys

import numpy as np
from compare import load


def diff(a, b):
    keys = sorted(set(a) & set(b))
    d = 100 * np.array([a[k] - b[k] for k in keys])
    half = 1.96 * d.std(ddof=1) / len(d) ** .5
    return {"pairs": len(d), "difference": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "pairs_that_differ": int((d != 0).sum())}


d, planned = sys.argv[1], int(sys.argv[2])
arms = {x: load(f"{d}:{x}") for x in ("orig", "S", "R")}
out = {"planned_pairs": planned, "S-orig": diff(arms["S"], arms["orig"]), "S-R": diff(arms["S"], arms["R"]), "R-orig": diff(arms["R"], arms["orig"])}
lo, hi = out["S-orig"]["ci95"]
if out["S-orig"]["pairs"] < .96 * planned:
    out["decision"] = "NONE: too few common pairs"
else:
    out["decision"] = "ADOPT" if lo > 0 else "SHELVE" if hi < 1.5 else "OPEN"
out["search_specific"] = out["S-R"]["ci95"][0] > 0
print(json.dumps(out, indent=1))
