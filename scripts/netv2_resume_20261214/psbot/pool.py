"""Gate, pool and judge the PSBot matches (PSBOT-DEPLOYED-PREREG.md, amendment of 2026-12-15).

    python pool.py network DECISION.json       -> "new" or "old"; fails unless FPDEPLOY's decision is final and complete
    python pool.py match ROOT PAIRS LABEL...   -> JSON; exit 1 if any match is invalid. A broken match is reported, never a crash."""
import json
import math
import statistics
import sys
from pathlib import Path

ITERATIONS, LIMIT_MS, SHARE = 88000, 15000, .95


def network(d):
    if d["blocks"] != list(range(8)) or d["blocks_without_result"] or d["planned_pairs"] != 2016:
        raise ValueError(f"FPDEPLOY is not complete: {d['blocks']}, {d['planned_pairs']} pairs")
    if d["primary"]["pairs"] < .9 * 2016:  # each arm of a valid block has at least 95% of its pairs
        raise ValueError(f"FPDEPLOY has only {d['primary']['pairs']} complete pairs")
    return {"PROMOTE": "new", "KEEP": "old"}[d["decision"].split(":")[0]]


def match(d, pairs):
    """One match: (record, its pair scores). Every search asked for counts; it is in time if PSBot had its result within 15 seconds."""
    rc = Path(f"{d}.rc").read_text().strip()
    if rc != "0":
        raise ValueError(f"the match ended with exit status {rc}")
    verdict = json.loads((d / "VERDICT.json").read_text())  # written only after the scorer's audit of teams, seats and clients
    trace = [json.loads(x) for x in (d / "search.jsonl").read_text().splitlines()]
    asked = [r for r in trace if r["asked"]]
    in_time = sum(r["search"] is not None and r["ms"] is not None and 0 <= r["ms"] <= LIMIT_MS for r in asked)
    wrong = sum(r["search"] is not None and r["iterations_per_world"] != ITERATIONS for r in asked)
    battles = [json.loads(x) for x in (d / "battles.jsonl").read_text().splitlines()]
    bad_time = sum(r["ms"] is not None and not (math.isfinite(r["ms"]) and r["ms"] >= 0) for r in asked)
    games = {}
    for r in battles:
        games.setdefault(r["pair"], []).append({"porygonraw": 1, "psbotraw": 0, "": .5}[r["winner"]])
    problems = [text for bad, text in (
        (verdict["pairs"] != pairs or len(games) != pairs or any(len(g) != 2 for g in games.values()), "wrong number of pairs"),
        (bad_time, f"{bad_time} searches with an impossible time"),
        ({r["battle"] for r in trace} != {r["roomid"] for r in battles}, "search log and battles disagree"),
        (any("random_fallbacks" not in c for c in verdict["clients"]), "a client did not count its random moves"),
        (wrong, f"{wrong} searches with a wrong budget"),
        (len(asked) != verdict["clients"][1]["search"]["asked"], "search log and client disagree"),
        (not asked or in_time < SHARE * len(asked), f"{in_time} of {len(asked)} searches in time")) if bad]
    return {"valid": not problems, "problems": problems, "asked": len(asked), "in_time": in_time,
            "slowest_ms": max((r["ms"] for r in asked if r["ms"] is not None), default=None), **verdict}, [sum(g) / 2 for g in games.values()]


def pool(root, pairs, labels):
    points, shards = [], []
    for label in labels:
        try:
            record, scores = match(root / label, pairs)
        except Exception as e:
            record, scores = {"valid": False, "problems": [f"{type(e).__name__}: {e}"]}, []
        shards.append({"match": label, **record})
        points += scores
    valid = all(s["valid"] for s in shards) and len(points) == pairs * len(labels)
    out = {"valid": valid, "pairs": len(points)}
    if len(points) > 1:
        mean = statistics.mean(points)
        half = 1.96 * statistics.stdev(points) / len(points) ** .5
        out |= {"score": mean, "interval_95": [mean - half, mean + half]}
    out["reading"] = ("VOID" if not valid else "PORYGON STRONGER" if mean - half > .5 else "PSBOT STRONGER" if mean + half < .5
                      else "LEVEL WITHIN THE INTERVAL")
    return out | {"matches": shards}


if __name__ == "__main__":
    if sys.argv[1] == "network":
        print(network(json.loads(Path(sys.argv[2]).read_text())))
    else:
        result = pool(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
        print(json.dumps(result, indent=1))
        sys.exit(0 if result["valid"] else 1)
