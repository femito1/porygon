"""Task lists of VALUEFIT2: python vf2_tasks.py DIR. The registered sizes are the defaults; only the smoke test overrides them, through VF2_SIZES."""
import os
import sys
from pathlib import Path

# data shards, pairs, seed; probe shards, pairs, seed; match shards, pairs, seed
SIZES = [int(x) for x in os.environ.get("VF2_SIZES", "100 100 8267000 32 20 8267100 64 80 8267200").split()]

if __name__ == "__main__":
    d = Path(sys.argv[1])
    ds, dp, d0, ps, pp, p0, ms, mp, m0 = SIZES
    for x in ("tasks", "claims", "stale", "failed", "parts", "alive", "data", "probe", "match"):
        (d / x).mkdir(exist_ok=True)
    data = [f"data{a}{k} {d0 + k} {dp} DUMP{' --no-search' if a == 'R' else ''}" for k in range(ds) for a in "SR"]
    probe = [f"probe-{r}{k} {p0 + k} {pp} LEAF=orig PROBE=S-{r}" for k in range(ps) for r in ("head", "full")]
    match = [f"{a}{k} {m0 + k} {mp} LEAF={a}" for k in range(ms) for a in ("orig", "S", "R")]
    for name, tasks in (("data", data), ("probe", probe), ("match", match)):
        (d / f"tasks/{name}.txt").write_text("\n".join(tasks) + "\n")
