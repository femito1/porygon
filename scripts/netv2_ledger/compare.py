"""Paired differences between search arms played on the same team seeds: python compare.py A_DIR:A_PREFIX B_DIR:B_PREFIX."""
import gzip
import json
import sys

import numpy as np


def load(spec):
    d, prefix = spec.split(":")
    out = {}
    for k in range(int(__import__("os").environ.get("SHARDS", "4"))):
        with gzip.open(f"{d}/{prefix}{k}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["kind"] == "game":
                    out.setdefault((k, r["id"].split(":")[0]), []).append(r["score"])
    return {key: np.mean(v) for key, v in out.items() if len(v) == 2}


a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b))
d = np.array([a[k] - b[k] for k in keys])
se = d.std(ddof=1) / len(d) ** .5
print(json.dumps({"pairs": len(d), "a": round(100 * np.mean([a[k] for k in keys]), 2), "b": round(100 * np.mean([b[k] for k in keys]), 2),
                  "a_minus_b": round(100 * d.mean(), 2), "ci95": [round(100 * (d.mean() - 1.96 * se), 2), round(100 * (d.mean() + 1.96 * se), 2)]}))
