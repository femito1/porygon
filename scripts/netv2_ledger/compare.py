"""Paired differences between search arms played on the same team seeds: python compare.py A_DIR:A_PREFIX B_DIR:B_PREFIX.
With one arm only, its score against the raw network. SHARDS (default 4) shards per arm. A pair counts only with exactly one game for
each seat (as check_complete.py)."""
import gzip
import json
import os
import sys

import numpy as np


def load(spec):
    d, prefix = spec.split(":")
    out = {}
    for k in range(int(os.environ.get("SHARDS", "4"))):
        seats = {}
        if not os.path.exists(f"{d}/{prefix}{k}.jsonl.gz"):  # check_complete.py reports it and holds the 98% line
            print(f"{prefix}{k}: missing shard", file=sys.stderr)
            continue
        with gzip.open(f"{d}/{prefix}{k}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["kind"] == "game":
                    p, s = r["id"].split(":")
                    seats.setdefault(p, []).append((int(s), r["score"]))
        for p, v in seats.items():
            if sorted(s for s, _ in v) == [0, 1]:
                out[(k, p)] = float(np.mean([z for _, z in v]))
    return out


def ci(x):
    se = x.std(ddof=1) / len(x) ** .5
    return [round(100 * (x.mean() - 1.96 * se), 2), round(100 * (x.mean() + 1.96 * se), 2)]


if __name__ == "__main__":
    a = load(sys.argv[1])
    if len(sys.argv) == 2:
        x = np.array(list(a.values()))
        print(json.dumps({"pairs": len(x), "score": round(100 * x.mean(), 2), "ci95": ci(x)}))
        sys.exit()
    b = load(sys.argv[2])
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    print(json.dumps({"pairs": len(d), "a": round(100 * np.mean([a[k] for k in keys]), 2), "b": round(100 * np.mean([b[k] for k in keys]), 2),
                      "a_minus_b": round(100 * d.mean(), 2), "ci95": ci(d)}))
