"""The match of PREREG.md: every shard proves what it is, then one verdict from all of them. D = tera's mean score of a pair of games in percentage points above 50.
score.py shard FILE TERA.pt CONTROL.pt SEED PAIRS_A_SHARD                     : exit 0 if this shard is whole and is what its number says (tera is side A in even shards, control in odd ones)
score.py score DIR TERA.pt CONTROL.pt SEED PAIRS_A_SHARD SHARDS TIME_FILE     : the verdict"""
import json
import math
import os
import sys
from pathlib import Path


def shard(path, tera, control, seed, size, sees=(True, True)):
    """the pairs of one shard as tera's scores (0, 1/4 .. 1) and its number of void games, after checking the file against its meta file and its name. sees: do tera and control see their own Tera types?"""
    path = Path(path)
    k = int(path.stem.split("-")[1])
    meta, recs = json.loads(path.with_suffix(".meta.json").read_text()), [json.loads(x) for x in path.read_text().splitlines()]
    a, b = (tera, control) if k % 2 == 0 else (control, tera)
    want = {"a_resolved": ["v2", os.path.realpath(a), 0.5], "b_resolved": ["v2", os.path.realpath(b), 0.5], "format": "gen9randombattle", "seed": seed, "shard": k, "first": k * size, "end": (k + 1) * size,
            "pairs": size, "own_tera_visible": list(sees if k % 2 == 0 else sees[::-1]), "env_v22a": True, "status": "done", "encoder": "v2"}
    bad = {x: meta.get(x) for x, v in want.items() if meta.get(x) != v}
    assert not bad, (path.name, "is not what it should be", bad)
    assert [r["pair"] for r in recs] == list(range(k * size, (k + 1) * size)), (path.name, "pairs missing or double")
    out, void = [], 0
    for r in recs:
        assert r["exp"] == meta["exp"] and r["shard"] == k and len(r["games"]) == 2 and all(g["winner"] == "tie" if g["void"] else g["winner"] in ("A", "B", "tie") and g["turns"] > 0 for g in r["games"]), (path.name, "pair", r["pair"])
        s = sum({"A": 1.0, "tie": 0.5, "B": 0.0}[g["winner"]] for g in r["games"]) / 2
        assert s == r["score"], (path.name, "pair", r["pair"], "score", r["score"], "winners", s)
        out.append(s if k % 2 == 0 else 1 - s)
        void += sum(bool(g["void"]) for g in r["games"])
    return out, void


def verdict(shards, time):
    """shards: [(tera's scores, void games)] in the order of their numbers"""
    s = [x for v, _ in shards for x in v]
    n, void = len(s), sum(v for _, v in shards)
    if void > 0.01 * 2 * n:
        return f"VOID: {void} of {2 * n} games"
    m = math.fsum(s) / n
    d, h = 100 * (m - 0.5), 196 * math.sqrt(math.fsum((x - m) ** 2 for x in s) / (n - 1)) / math.sqrt(n)
    # the scores are quarters: rounding only removes float noise at the borders
    word = "ADVANCE" if round(d, 9) >= 1 and d - h > 0 else "CLOSED" if d + h < 1 else "UNDECIDED"
    side = [100 * (st - 0.5) for st in (math.fsum(x for v, _ in shards[i::2] for x in v) / max(1, sum(len(v) for v, _ in shards[i::2])) for i in (0, 1))]
    return f"{word}: D = {d:+.2f} [{d - h:+.2f}, {d + h:+.2f}], {n} pairs, {void} void games; tera as side A / B: {side[0]:+.2f} / {side[1]:+.2f}\n{time}"


if __name__ == "__main__":
    what, path, tera, control, seed, size = *sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6])
    if what == "shard":
        shard(path, tera, control, seed, size)
    elif what == "score":
        time = Path(sys.argv[8]).read_text().strip()
        assert time.startswith("EQUAL TIME"), time
        files = [Path(path) / f"shard-{k:04d}.jsonl" for k in range(int(sys.argv[7]))]
        print(verdict([shard(f, tera, control, seed, size) for f in files], time))
    else:
        sys.exit(f"unknown: {what}")
