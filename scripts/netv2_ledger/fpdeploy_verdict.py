"""Verdicts of the Foul Play deployment match (FPDEPLOY-PREREG.md).
    python fpdeploy_verdict.py block RUN PAIRS   one block of one arm -> JSON; exit 1 if it must be replayed (never looks at the score)
    python fpdeploy_verdict.py decide DIR        blocks/{new,old}-B.json -> the paired contrast and the decision"""
import json
import math
import statistics
import sys
from pathlib import Path

import fp_verdict

MIN_SHARE, MIN_TOTAL, MARGIN = 0.95, 1700, 0.03


def block(run, pairs):
    fp_verdict.MIN_PAIRS = math.ceil(MIN_SHARE * pairs)
    a = fp_verdict.arm(run, pairs)
    logs, battles = json.loads((run / "crashes.json").read_text()), fp_verdict.rows(run / "battles.jsonl")
    ours = {fp_verdict.norm(r["player"]) for r in fp_verdict.rows(run / "results.jsonl") if r.get("player")}
    finished = set(logs["finished"])
    # every battle Foul Play did not play to its end: our score in it as recorded, by pair
    a["unfinished"] = [{"battle": b["roomid"], "pair": str(b["pair"]), "won": fp_verdict.norm(b["winner"] or "") in ours}
                       for b in battles if b["roomid"] not in finished]
    a["crashes"] = logs["crashes"]
    unknown = {c["battle"] for c in logs["crashes"] if c["battle"]} - {u["battle"] for u in a["unfinished"]}
    if unknown:
        a["problems"].append(f"crashed battles the server does not list as unfinished: {sorted(unknown)}")
        a["valid"] = False
    return a


def contrast(pairs):
    """pairs: list of (new, old) pair scores."""
    if len(pairs) < 2:
        return {"pairs": len(pairs)}
    d = [x - y for x, y in pairs]
    return {"pairs": len(d), "new": statistics.mean(x for x, _ in pairs), "new_95": fp_verdict.interval([x for x, _ in pairs]),
            "old": statistics.mean(y for _, y in pairs), "old_95": fp_verdict.interval([y for _, y in pairs]),
            "difference": statistics.mean(d), "difference_95": fp_verdict.interval(d)}


def decision(c):
    if c["pairs"] < MIN_TOTAL:
        return f"NONE: {c['pairs']} pairs, at least {MIN_TOTAL} registered"
    low = c["difference_95"][0]
    if c["new_95"][0] <= .5:
        return "KEEP: the new network is not shown to beat Foul Play"
    if low > 0:
        return "PROMOTE: better against Foul Play"
    if low > -MARGIN:
        return "PROMOTE: less than 3 points worse against Foul Play, and better head to head"
    return "KEEP: not shown to be within 3 points"


def decide(root):
    views = {"primary": [], "as_played": [], "unfinished_lost": [], "worst_for_new": [], "worst_for_old": []}
    used, void, left_out, crashes = [], [], {"new": 0, "old": 0}, {"new": 0, "old": 0}
    for b in sorted({int(p.stem.split("-")[1]) for p in (root / "blocks").glob("*.json")}):
        paths = {arm: root / "blocks" / f"{arm}-{b}.json" for arm in ("new", "old")}
        both = {arm: json.loads(p.read_text()) if p.exists() else {"valid": False} for arm, p in paths.items()}
        if not all(x["valid"] for x in both.values()):
            void.append(b)
            continue
        used.append(b)
        gifts = {}  # arm -> pair -> points won in battles Foul Play did not finish
        for arm, x in both.items():
            crashes[arm] += len(x["crashes"])
            left_out[arm] += len({u["pair"] for u in x["unfinished"]})
            gifts[arm] = {}
            for u in x["unfinished"]:
                gifts[arm][u["pair"]] = gifts[arm].get(u["pair"], 0) + u["won"] / 2
        new, old = both["new"], both["old"]
        for k in sorted(set(new["pair_scores"]) & set(old["pair_scores"]), key=int):
            assert new["teams"][k] == old["teams"][k], f"block {b} pair {k}: different teams"
            n, o, gn, go = new["pair_scores"][k], old["pair_scores"][k], gifts["new"].get(k, 0), gifts["old"].get(k, 0)
            views["as_played"].append((n, o))
            views["unfinished_lost"].append((n - gn, o - go))
            views["worst_for_new"].append((n - gn, o))
            views["worst_for_old"].append((n, o - go))
            if k not in gifts["new"] and k not in gifts["old"]:
                views["primary"].append((n, o))
    out = {"blocks": used, "void_blocks": void, "crashes": crashes, "pairs_left_out": left_out}
    for name, pairs in views.items():
        c = contrast(pairs)
        out[name] = c | {"decision": decision(c)}
    out["decision"] = out["primary"]["decision"]
    out["same_decision_in_every_view"] = len({out[v]["decision"].split(":")[0] for v in views}) == 1
    return out


if __name__ == "__main__":
    if sys.argv[1] == "block":
        r = block(Path(sys.argv[2]), int(sys.argv[3]))
        print(json.dumps(r, allow_nan=False))
        sys.exit(0 if r["valid"] else 1)
    print(json.dumps(decide(Path(sys.argv[2])), indent=1, allow_nan=False))
