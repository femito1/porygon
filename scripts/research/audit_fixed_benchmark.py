"""Audit a fixed-n duplicate benchmark without importing models or inference libraries.

Usage: python audit_fixed_benchmark.py RUN --expected-pairs 500
Exit 0 requires every planned pair, exactly two games per pair, and valid outcomes.
Incomplete measurements remain reportable; they do not silently pass fixed-n validation.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


def norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def audit(battles, players, expected_pairs):
    if expected_pairs < 2:
        raise ValueError("expected_pairs must be at least 2")
    ours = {norm(x) for x in players}
    if not ours:
        raise ValueError("no player identities supplied")
    pairs, rooms, errors = {}, set(), []
    for row in battles:
        room = row.get("roomid")
        participants = {norm(row.get("p1", "")), norm(row.get("p2", ""))}
        if len(participants & ours) != 1:
            errors.append(f"{room}: expected exactly one candidate player")
            continue
        if not room or room in rooms:
            errors.append(f"duplicate or absent room id: {room}")
            continue
        rooms.add(room)
        pid, game = row.get("pair"), row.get("game")
        if type(pid) is not int or not 0 <= pid < expected_pairs or type(game) is not int or game not in (0, 1):
            errors.append(f"{room}: invalid planned pair/game {pid}/{game}")
            continue
        slot = pairs.setdefault(pid, {})
        if game in slot:
            errors.append(f"duplicate pair/game {pid}/{game}")
            continue
        winner = norm(row.get("winner") or "")
        if winner and winner not in participants:
            errors.append(f"{room}: winner is not a participant")
            continue
        slot[game] = 0.5 if not winner else float(winner in ours)
    complete = [mean(pair.values()) for pair in pairs.values() if len(pair) == 2]
    completed_games = sum(len(pair) for pair in pairs.values())
    observed_score = sum(sum(pair.values()) for pair in pairs.values())
    missing_pairs = sorted(set(range(expected_pairs)) - set(pairs))
    incomplete = sorted(pid for pid, pair in pairs.items() if len(pair) != 2)
    missing_games = 2 * expected_pairs - completed_games
    estimate = mean(complete) if complete else None
    half = 1.96 * stdev(complete) / math.sqrt(len(complete)) if len(complete) >= 2 else None
    return {
        "status": "COMPLETE" if not errors and not missing_pairs and not incomplete else "INCOMPLETE_OR_INVALID",
        "expected_pairs": expected_pairs,
        "complete_pairs": len(complete),
        "completed_games": completed_games,
        "missing_games": missing_games,
        "absent_pair_ids": missing_pairs,
        "incomplete_pair_ids": incomplete,
        "errors": errors,
        "pair_mean": estimate,
        "pair_mean_ci95": None if half is None else [estimate - half, estimate + half],
        # Identification bounds, NOT a confidence interval: assign every missing game 0 or 1.
        "planned_score_missing_outcome_bounds": [observed_score / (2 * expected_pairs),
                                                   (observed_score + missing_games) / (2 * expected_pairs)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--expected-pairs", type=int, required=True)
    ap.add_argument("--player", action="append", default=[])
    args = ap.parse_args()
    results_path = args.run / "results.jsonl"
    results = [json.loads(line) for line in results_path.open() if line.strip()] if results_path.exists() else []
    players = args.player or sorted({r["player"] for r in results if r.get("player")})
    # Stream battle rows; team fields can be large and are not needed by the audit.
    rows = (json.loads(line) for line in (args.run / "battles.jsonl").open() if line.strip())
    result = audit(rows, players, args.expected_pairs)
    result["result_status_counts"] = dict(Counter(r.get("status", "missing") for r in results))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "COMPLETE" else 2)


if __name__ == "__main__":
    main()
