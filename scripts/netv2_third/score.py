"""python -m scripts.netv2_third.score DIR [SEEDS]: the table and verdict of PREREG.md. SEEDS below 200 only after the deadline."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

SEEDS, GAMES, NETS = range(5001, 5201), 125, ["363404a17d7a", "48926a2c88fe", "f0cacfd680b2", "d4cab2e4988a"]
need = int(sys.argv[2]) if len(sys.argv) > 2 else len(SEEDS)
files = sorted(glob.glob(sys.argv[1] + "/*.jsonl"))
assert len(files) == need, f"{len(files)} seeds finished, {need} wanted: not scored"
rows = []
for f in files:
    part = [json.loads(line) for line in open(f)]
    c, ids = part[0], [r["id"] for r in part if "id" in r]
    assert c["kind"] == "config" and part[-1]["kind"] == "end" and int(c["seed"]) == int(Path(f).stem) in SEEDS and int(c["games"]) == GAMES and c["sha"] == NETS and len(ids) == len(set(ids)), f
    rows += part
same, split, void = ([r for r in rows if r["kind"] == k] for k in ("same", "split", "void"))
known = [r for r in void if r["picks"]["M2"] is not None and r["picks"]["M2"] == r["picks"]["M3"]]  # M3 - M2 is 0 whatever the battles would have said
lost, errors, n = len(void) - len(known), sum(r["kind"] == "error" for r in rows), len(same) + len(split) + len(void)
bad = (lost + errors) / n
print(f"{n} searched decisions, {len(split)} with different picks, {len(void)} void of which {len(known)} with M3 = M2, {errors} game errors: {100 * bad:.2f}% lost for the rule")


def gain(a, b, judge):
    """Mean over the decisions where both picks are known: mean, 95% interval, share with different picks, number."""
    d, differ = [], 0
    for r in same + split + void:
        x, y = r["picks"][a], r["picks"][b]
        if x is None or y is None or (r["kind"] == "void" and x != y):
            continue
        if x == y:
            d.append(0.)
            continue
        use = np.array([(k % 4 > 0) == judge for k in r["k"]])
        if use.any():
            d.append(100 * (np.array(r["won"][str(x)]) - np.array(r["won"][str(y)]))[use].mean())
            differ += 1
    d = np.array(d)
    e = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - e, d.mean() + e, differ / len(d), len(d)


for a, b in (("M3", "M2"), ("M2", "S"), ("SG", "M2"), ("PG", "M2"), ("all", "M3"), ("M3", "S")):
    j, s = gain(a, b, True), gain(a, b, False)
    print(f"{a:>3} minus {b:<2} n {j[4]:6d} differ in {100 * j[3]:4.1f}% | judge {j[0]:+.3f} [{j[1]:+.3f}, {j[2]:+.3f}] | ourselves {s[0]:+.3f} [{s[1]:+.3f}, {s[2]:+.3f}]")
m, lo, hi, _, k = gain("M3", "M2", True)
print(f"if every lost decision had gone fully one way: {(m * k - 100 * lost) / (k + lost):+.3f} to {(m * k + 100 * lost) / (k + lost):+.3f}")
print("VERDICT", "none: not fit" if bad > .05 else ("GOOD" + (", but below +0.10: small" if hi < .10 else "")) if lo > 0 else "NO" if hi < .10 else "OPEN")
