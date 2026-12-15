"""Verdicts of the Foul Play deployment match (FPDEPLOY-PREREG.md).
    python fpdeploy_verdict.py block RUN PAIRS   one block of one arm -> JSON; exit 1 if it must be replayed (never looks at the score)
    python fpdeploy_verdict.py decide DIR        blocks/{new,old}-B.json -> the paired contrast and the decision"""
import json
import math
import statistics
import sys
from pathlib import Path

import fp_verdict

MIN_SHARE, MIN_TOTAL = 0.95, 1700


def block(run, pairs):
    fp_verdict.MIN_PAIRS = math.ceil(MIN_SHARE * pairs)
    a = fp_verdict.arm(run, pairs)
    crashed = {c["battle"] for c in json.loads((run / "crashes.json").read_text())}
    rooms = {b["roomid"]: str(b["pair"]) for b in fp_verdict.rows(run / "battles.jsonl")}
    a["crashes"] = len(crashed)
    a["crashed_pairs"] = sorted({rooms[c] for c in crashed if c in rooms}, key=int)
    return a


def contrast(pairs):
    """pairs: list of (new, old) pair scores."""
    d = [x - y for x, y in pairs]
    return {"pairs": len(d), "new": statistics.mean(x for x, _ in pairs), "new_95": fp_verdict.interval([x for x, _ in pairs]),
            "old": statistics.mean(y for _, y in pairs), "old_95": fp_verdict.interval([y for _, y in pairs]),
            "difference": statistics.mean(d), "difference_95": fp_verdict.interval(d)}


def decide(root):
    clean, played, used, void, crashes = [], [], [], [], {"new": 0, "old": 0}
    blocks = sorted({int(p.stem.split("-")[1]) for p in (root / "blocks").glob("*.json")})
    for b in blocks:
        paths = [root / "blocks" / f"{arm}-{b}.json" for arm in ("new", "old")]
        both = [json.loads(p.read_text()) if p.exists() else {"valid": False} for p in paths]
        if not all(x["valid"] for x in both):
            void.append(b)
            continue
        new, old = both
        used.append(b)
        crashes["new"] += new["crashes"]
        crashes["old"] += old["crashes"]
        for k in sorted(set(new["pair_scores"]) & set(old["pair_scores"]), key=int):
            assert new["teams"][k] == old["teams"][k], f"block {b} pair {k}: different teams"
            row = (new["pair_scores"][k], old["pair_scores"][k])
            played.append(row)
            if k not in new["crashed_pairs"] and k not in old["crashed_pairs"]:
                clean.append(row)
    out = {"blocks": used, "void_blocks": void, "crashes": crashes, "primary": contrast(clean), "as_played": contrast(played)}
    c = out["primary"]
    lo, hi = c["difference_95"]
    if c["pairs"] < MIN_TOTAL:
        out["decision"] = f"NONE: {c['pairs']} pairs, at least {MIN_TOTAL} registered"
    elif lo > 0 and c["new_95"][0] > .5:
        out["decision"] = "PROMOTE: better against Foul Play"
    elif hi < 0:
        out["decision"] = "KEEP: the new network is worse against Foul Play"
    elif lo > -.02 and c["new_95"][0] > .5:
        out["decision"] = "PROMOTE: at most 2 points worse against Foul Play, and better head to head"
    else:
        out["decision"] = "KEEP: not shown to be within 2 points"
    return out


if __name__ == "__main__":
    if sys.argv[1] == "block":
        r = block(Path(sys.argv[2]), int(sys.argv[3]))
        print(json.dumps(r, allow_nan=False))
        sys.exit(0 if r["valid"] else 1)
    print(json.dumps(decide(Path(sys.argv[2])), indent=1, allow_nan=False))
