"""Audited verdicts for the Foul Play lane and the deployment decision (COOLED-FOUL-PLAY-PREREG.md).

    python fp_verdict.py arm RUN PAIRS      one match -> JSON; "valid" needs the iteration check and the registered pairs
    python fp_verdict.py decide LANE ROOT   ARM-*.json in LANE + the panels under ROOT -> DECISION JSON
"""
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

from audit_fixed_benchmark import audit, norm

MIN_PAIRS = 480
MARGIN = 0.05  # a candidate may be at most five points worse than the incumbent on the same teams


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def interval(values):
    centre = statistics.mean(values)
    half = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return [centre - half, centre + half]


def arm(run, expected):
    """Score one Foul Play run directory from its server log, reconciled with the client's own results."""
    battles, results = rows(run / "battles.jsonl"), rows(run / "results.jsonl")
    ours = {norm(r["player"]) for r in results if r.get("player")}
    report = audit(battles, ours, expected)
    problems = list(report["errors"])
    server = {b["roomid"]: b for b in battles}
    client = [r for r in results if r["status"] in ("win", "loss", "tie")]
    for r in client:
        b = server.get(r["battle"])
        winner = norm(b["winner"] or "") if b else None
        seen = None if b is None else "tie" if not winner else "win" if winner in ours else "loss"
        if seen != r["status"]:
            problems.append(f"{r['battle']}: client {r['status']}, server {seen}")
    if len({r["battle"] for r in client}) != len(client):
        problems.append("the client reports a battle twice")
    unreported = len(set(server) - {r["battle"] for r in client})
    if unreported:
        problems.append(f"{unreported} server battles have no client result")
    scores, teams, games = {}, {}, {}
    for b in battles:
        games.setdefault(b["pair"], {})[b["game"]] = b
    for pair, both in games.items():
        if set(both) != {0, 1}:
            continue
        sides = []
        for game in (0, 1):
            b = both[game]
            own = {norm(b["p1"]): b["p1team"], norm(b["p2"]): b["p2team"]}
            me = next(p for p in own if p in ours)
            them = next(p for p in own if p != me)
            sides.append((own[me], own[them]))
        if sides[0] != sides[1][::-1]:
            problems.append(f"pair {pair}: teams did not swap")
        scores[pair] = sum(0.5 if not b["winner"] else float(norm(b["winner"]) in ours) for b in both.values()) / 2
        teams[pair] = json.dumps(sides[0], sort_keys=True)
    if (run / "ITERS_MISMATCH").exists() or not (run / "ITERS_OK").exists():
        problems.append("the fixed-iteration check did not pass")
    if len(scores) < MIN_PAIRS:
        problems.append(f"{len(scores)} complete pairs, at least {MIN_PAIRS} registered")
    return {"valid": not problems, "problems": problems, "pairs": len(scores), "games": len(battles),
            "missing_games": report["missing_games"], "client_statuses": dict(Counter(r["status"] for r in results)),
            "score": statistics.mean(scores.values()) if scores else None,
            "interval_95": interval(list(scores.values())) if len(scores) > 1 else None,
            "pair_scores": {str(k): scores[k] for k in sorted(scores)}, "teams": {str(k): teams[k] for k in sorted(teams)}}


def lower(path):
    return json.loads(path.read_text())["candidate_score_95"]["interval"][0] if path.exists() else None


def qualified(root):
    """The candidates whose registered panel against cooled G9q 2.035B has a lower bound above 50%; None = no panel."""
    bounds = {"g9q": lower(root / "cd4955/promotion.json"), "p4": lower(root / "cdp4/reference.json")}
    return {name: None if value is None else value > 0.5 for name, value in bounds.items()}


def decide(lane, root):
    arms = {p.stem[4:]: json.loads(p.read_text()) for p in lane.glob("ARM-*.json")}
    status, passed = qualified(root), []
    out = {"qualified": status, "arms": {}, "contrasts": {}}
    for name, a in arms.items():
        out["arms"][name] = {k: a[k] for k in ("valid", "problems", "pairs", "score", "interval_95")}
    base = arms.get("reference")
    for name in (n for n, ok in status.items() if ok):
        a = arms.get(name)
        if not (a and a["valid"] and base and base["valid"]):
            out["contrasts"][name] = "not available: a match is missing or void"
            continue
        common = [k for k in a["pair_scores"] if k in base["pair_scores"]]
        if any(a["teams"][k] != base["teams"][k] for k in common) or len(common) < MIN_PAIRS:
            out["contrasts"][name] = "not available: the two matches do not share enough team pairs"
            continue
        change = [a["pair_scores"][k] - base["pair_scores"][k] for k in common]
        bounds = interval(change)
        ok = a["interval_95"][0] > 0.5 and bounds[0] > -MARGIN
        out["contrasts"][name] = {"pairs": len(common), "difference": statistics.mean(change), "interval_95": bounds,
                                  "passes": ok}
        if ok:
            passed.append(name)
    network, reason = "reference", "no candidate passed"
    if len(passed) == 1:
        network, reason = passed[0], "the only candidate that passed"
    elif len(passed) == 2:
        lines = lower(root / "cdp4/lines.json")
        network = "p4" if lines is not None and lines > 0.5 else "g9q"
        reason = "both passed; " + ("no direct panel, G9q by rule" if lines is None else "chosen by the direct panel")
    return out | {"passed": passed, "network": network, "reason": reason}


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    result = {"arm": lambda: arm(Path(rest[0]), int(rest[1])), "decide": lambda: decide(Path(rest[0]), Path(rest[1])),
              "qualified": lambda: qualified(Path(rest[0]))}[command]()
    print(json.dumps(result, indent=1, allow_nan=False))
