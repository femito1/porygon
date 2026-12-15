"""Completeness of an honest.py panel: python check_complete.py DIR PREFIX SHARDS PAIRS SEED0. Every shard must carry its seed and an
end record; a pair counts only with exactly one game for each seat. Prints a report; exit 1 if fewer than 98% of pairs are complete."""
import gzip
import json
import os
import sys

d, prefix, shards, pairs, seed0 = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
done, problems = 0, []
for k in range(shards):
    if not os.path.exists(f"{d}/{prefix}{k}.jsonl.gz"):
        problems.append(f"shard {k}: missing")
        continue
    recs = [json.loads(line) for line in gzip.open(f"{d}/{prefix}{k}.jsonl.gz", "rt")]
    config = recs[0]
    if config.get("kind") != "config" or int(config["seed"]) != seed0 + k or int(config["pairs"]) != pairs:
        problems.append(f"shard {k}: config {config}")
        continue
    if not any(r["kind"] == "end" for r in recs):
        problems.append(f"shard {k}: no end record")
        continue
    seats = {}
    for r in recs:
        if r["kind"] == "game":
            p, s = map(int, r["id"].split(":"))
            seats.setdefault(p, []).append(s)
    ok = [p for p in range(pairs) if sorted(seats.get(p, [])) == [0, 1]]
    done += len(ok)
    if len(ok) < pairs:
        problems.append(f"shard {k}: incomplete pairs {sorted(set(range(pairs)) - set(ok))}")
report = {"prefix": prefix, "complete_pairs": done, "expected": shards * pairs, "problems": problems}
print(json.dumps(report))
sys.exit(0 if done >= 0.98 * shards * pairs else 1)
