"""python -m scripts.netv2_third.score DIR [SEEDS]: the table and verdict of PREREG.md."""
import glob
import json
import sys

import numpy as np

need = int(sys.argv[2]) if len(sys.argv) > 2 else 60
files = sorted(glob.glob(sys.argv[1] + "/*.jsonl"))
assert len(files) == need, f"{len(files)} seeds finished, {need} wanted: not scored"
rows = [json.loads(line) for f in files for line in open(f)]
assert sum(r["kind"] == "end" for r in rows) == need and len({json.dumps(r["sha"]) for r in rows if r["kind"] == "config"}) == 1
same, split, void = ([r for r in rows if r["kind"] == k] for k in ("same", "split", "void"))
n = len(same) + len(split)
bad = (len(void) + sum(r["kind"] == "error" for r in rows)) / (n + len(void))
print(f"{n} searched decisions, {len(split)} with different picks, {100 * bad:.2f}% void")


def gain(a, b, judge):
    d = np.zeros(n)
    for i, r in enumerate(split):
        use = np.array([(k % 4 > 0) == judge for k in r["k"]])
        x, y = (np.array(r["won"][str(r["picks"][m])])[use] for m in (a, b))
        d[i] = 100 * (x - y).mean() if use.any() else 0
    e = 1.96 * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), d.mean() - e, d.mean() + e, np.mean([r["picks"][a] != r["picks"][b] for r in split]) * len(split) / n


for a, b in (("M3", "M2"), ("M2", "S"), ("SG", "M2"), ("PG", "M2"), ("all", "M3"), ("M3", "S")):
    j, s = gain(a, b, True), gain(a, b, False)
    print(f"{a:>3} minus {b:<2} differ in {100 * j[3]:4.1f}% | judge {j[0]:+.3f} [{j[1]:+.3f}, {j[2]:+.3f}] | ourselves {s[0]:+.3f} [{s[1]:+.3f}, {s[2]:+.3f}]")
_, lo, hi, _ = gain("M3", "M2", True)
print("VERDICT", "none: not fit" if bad > .05 else "GOOD" if lo > 0 else "NO" if hi < .10 else "OPEN")
