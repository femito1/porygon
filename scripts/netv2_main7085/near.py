"""near.py A B : did two networks that are the same function play the same games? The same records, choices and scores; values may differ by 0.002 (another path through the same sums on the card)."""
import json
import sys


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= .002
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k != "seconds")
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


a, b = ([x for x in map(json.loads, open(p)) if x["kind"] != "config"] for p in sys.argv[1:])
bad = [i for i, (x, y) in enumerate(zip(a, b)) if not same(x, y)]
print(f"{len(a)} and {len(b)} records, {len(bad)} different" + (f", the first: {a[bad[0]]} / {b[bad[0]]}"[:600] if bad else ""))
sys.exit(bool(bad) or len(a) != len(b) or len(a) < 50)
