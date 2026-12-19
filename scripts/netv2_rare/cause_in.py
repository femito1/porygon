"""CAUSE-PREREG.md, test B: which stored TEST positions are judged again. The tenth with the highest search lead q(a) - v, and --part of the others.
usage: cause_in.py 'LABELS_GLOB' OUT_DIR PART SHARDS   -> OUT_DIR/<seed>-<shard>.jsonl (roots.py --more reads them), OUT_DIR/positions.json"""
import glob, hashlib, json, os, re, sys
from collections import defaultdict

pattern, out, part, shards = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
u = lambda salt, g: int(hashlib.sha256((salt + g).encode()).hexdigest()[:8], 16) / 2**32  # noqa: E731
rows, heads = [], {}
for path in sorted(glob.glob(pattern)):
    with open(path) as f:
        head = f.readline(); seed = json.loads(head)["seed"]; heads[seed] = head
        for line in f:
            if line.startswith('{"kind": "root"') and line.endswith("\n"):
                g = f"{seed}:" + re.match(r'\{"kind": "root", "id": "(\d+)"', line)[1]
                if u("learn", g) < .20:  # learn.py's test games
                    r = json.loads(line)
                    rows.append((r["q"][str(r["a"])] - r["v"], g, seed, line, r))
assert len({r[1] for r in rows}) == len(rows)
rows.sort(key=lambda r: -r[0]); high = len(rows) // 10
keep = [(r, i < high) for i, r in enumerate(rows) if i < high or u("cause", r[1]) < part]
files, info = defaultdict(list), {}
for (lead, g, seed, line, r), top in keep:
    files[seed, int(u("shard", g) * shards)].append(line)
    info[g] = {"lead": lead, "top": top, "ra": r["ra"], "rb": r["rb"], "v": r["v"], "turn": r["turn"], "d0": r["d0"], "pb": r["pb"], "a": r["a"], "b": r["b"], "ends": r["ends"]}
os.makedirs(out, exist_ok=True)
for (seed, k), lines in files.items():
    with open(f"{out}/{seed}-{k}.jsonl", "w") as f:
        f.writelines([heads[seed], *lines])
json.dump({"test": len(rows), "high": high, "others": len(rows) - high, "kept": len(keep), "positions": info}, open(f"{out}/positions.json", "w"))
print({"test": len(rows), "high": high, "kept": len(keep), "files": len(files), "lead at the cut": rows[high - 1][0]})
