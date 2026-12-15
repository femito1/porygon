"""Verdicts of the Foul Play deployment match (FPDEPLOY-PREREG.md).
    python fpdeploy_verdict.py block RUN PAIRS PLAYED_BY  one block of one arm -> JSON; exit 1 if it must be replayed (never looks at the score)
    python fpdeploy_verdict.py decide DIR BLOCKS PAIRS   claims/B/{new,old}.json -> the paired contrast and the decision"""
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

import fp_verdict

MIN_SHARE, MARGIN = 0.95, 0.03


def block(run, pairs):
    fp_verdict.MIN_PAIRS = math.ceil(MIN_SHARE * pairs)
    logs, battles = json.loads((run / "crashes.json").read_text()), fp_verdict.rows(run / "battles.jsonl")
    results = fp_verdict.rows(run / "results.jsonl")
    with tempfile.TemporaryDirectory() as t:  # a game our client gave up is audited by its outcome like any other; its "end" keeps it out of the played ones
        for f in run.iterdir():
            if f.name != "results.jsonl":
                (Path(t) / f.name).symlink_to(f.resolve())
        fixed = [r | {"status": r["outcome"]} if r["status"] == "timeout" and r.get("outcome") and r["end"] != "played" else r for r in results]
        (Path(t) / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fixed))
        a = fp_verdict.arm(Path(t), pairs)
    ours = {fp_verdict.norm(r["player"]) for r in results if r.get("player")}
    ends = {r["battle"]: r["end"] for r in results if r.get("battle")}
    finished = set(logs["finished"])
    # a battle counts as played only if the server ended it on the board and Foul Play's own log followed it to the end
    score, a["not_played"] = {}, []
    for b in battles:
        key = f"{b['pair']}:{b['game']}"
        if ends.get(b["roomid"]) == "played" and b["roomid"] in finished:
            score[key] = .5 if not b["winner"] else float(fp_verdict.norm(b["winner"]) in ours)
        else:
            a["not_played"].append({"game": key, "battle": b["roomid"], "end": ends.get(b["roomid"]), "followed": b["roomid"] in finished})
    a["played"] = score
    a["recorded"] = {f"{b['pair']}:{b['game']}": .5 if not b["winner"] else float(fp_verdict.norm(b["winner"]) in ours) for b in battles}
    a["crashes"] = logs["crashes"]
    lost = {c["battle"] for c in logs["crashes"] if c["battle"]} - {u["battle"] for u in a["not_played"]}
    if lost:
        a["problems"].append(f"crashed battles the server does not list as unplayed: {sorted(lost)}")
    if any(c["state"] == "unknown" for c in logs["crashes"]):
        a["problems"].append("a crash that cannot be placed in a battle or between battles")
    a["valid"] = not a["problems"]
    return a


def contrast(rows):
    """rows: list of (new, old) pair scores."""
    if len(rows) < 2:
        return {"pairs": len(rows)}
    d = [x - y for x, y in rows]
    return {"pairs": len(d), "new": statistics.mean(x for x, _ in rows), "new_95": fp_verdict.interval([x for x, _ in rows]),
            "old": statistics.mean(y for _, y in rows), "old_95": fp_verdict.interval([y for _, y in rows]),
            "difference": statistics.mean(d), "difference_95": fp_verdict.interval(d)}


def promotes(c):
    return c["pairs"] > 1 and c["new_95"][0] > .5 and c["difference_95"][0] > -MARGIN


def decide(root, blocks, pairs):
    """Every planned pair of every planned block is in the worst and best cases; the primary has the pairs played on the board in both arms."""
    data, waiting = {}, []
    for b in range(blocks):
        both = {}
        for arm in ("new", "old"):
            p = root / "claims" / str(b) / f"{arm}.json"
            both[arm] = json.loads(p.read_text()) if p.exists() else {"valid": False}
        if all(x["valid"] for x in both.values()) and both["new"]["played_by"] == both["old"]["played_by"]:  # one lane, machine and K per block
            data[b] = both
        else:
            waiting.append(b)
    out = {"blocks": sorted(data), "blocks_without_result": waiting, "planned_pairs": blocks * pairs, "not_played": {}, "never_finished": {}, "crashes": {}}
    for arm in ("new", "old"):
        out["not_played"][arm] = sum(len(x[arm]["not_played"]) for x in data.values())
        out["never_finished"][arm] = sum(2 * pairs - len(x[arm]["recorded"]) for x in data.values())
        out["crashes"][arm] = sum(len(x[arm]["crashes"]) for x in data.values())
    views = {"primary": [], "as_recorded": [], "worst_for_new": [], "best_for_new": []}
    for b, x in data.items():
        for k in range(pairs):
            tn, to = (x[arm]["teams"].get(str(k)) for arm in ("new", "old"))
            assert tn is None or to is None or tn == to, f"block {b} pair {k}: different teams"

            def pair(arm, kind, missing=None):
                v = [x[arm][kind].get(f"{k}:{g}", missing) for g in (0, 1)]
                return None if None in v else sum(v) / 2
            for name, kind in (("primary", "played"), ("as_recorded", "recorded")):
                row = (pair("new", kind), pair("old", kind))
                if None not in row:
                    views[name].append(row)
            views["worst_for_new"].append((pair("new", "played", 0.), pair("old", "played", 1.)))
            views["best_for_new"].append((pair("new", "played", 1.), pair("old", "played", 0.)))
    for name, rows in views.items():
        c = contrast(rows)
        out[name] = c | {"promotes": promotes(c)}
    main, worst, best = (out[v]["promotes"] for v in ("primary", "worst_for_new", "best_for_new"))
    if waiting:
        out["decision"] = f"NONE YET: blocks {waiting} have no valid result; find the cause, then let the lane go on"
    elif main and worst:
        better = out["primary"]["difference_95"][0] > 0
        out["decision"] = "PROMOTE: " + ("better against Foul Play" if better else "less than 3 points worse against Foul Play, and better head to head")
    elif main:
        out["decision"] = "KEEP: the case for the new network depends on games that were not played"
    else:
        c = out["primary"]
        why = "not shown to beat Foul Play" if c["pairs"] > 1 and c["new_95"][0] <= .5 else "not shown to be within 3 points"
        out["decision"] = f"KEEP: {why}" + (" (games that were not played could change this)" if best else "")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "block":
        r = block(Path(sys.argv[2]), int(sys.argv[3])) | {"played_by": sys.argv[4]}
        print(json.dumps(r, allow_nan=False))
        sys.exit(0 if r["valid"] else 1)
    print(json.dumps(decide(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])), indent=1, allow_nan=False))
