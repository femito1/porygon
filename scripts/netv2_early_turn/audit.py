"""Require the full fixed pilot and summarize paired continuation contrasts by original battle."""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def audit(rows):
    if len(rows) < 2 or rows[0]["kind"] != "config" or rows[-1]["kind"] != "end":
        raise ValueError("missing config or terminal record")
    config, end = rows[0], rows[-1]
    proposal = config.get("proposal", "logit")
    if proposal not in ("logit", "lookahead2"):
        raise ValueError("unknown action proposal")
    lookahead = proposal == "lookahead2"
    turns = (5,) if lookahead else (5, 10, 15)
    if tuple(config.get("turns", turns)) != turns:
        raise ValueError("turn schedule differs from the proposal design")
    if config["games"] < 1 or config["replicates"] < 1:
        raise ValueError("nonpositive game or replicate count")
    games = set(range(config["games"]))
    replicates = range(config["replicates"])
    originals, roots, continuations = {}, {}, {}
    for row in rows[1:-1]:
        kind = row["kind"]
        if kind == "root":
            key = (row["game"], row["turn"])
            if key in roots or key[0] not in games or key[1] not in turns or key[0] in originals:
                raise ValueError(f"unexpected or late root {key}")
            if ([choice["side"] for choice in row["choices"]] != [0, 1]
                    or row["alternate"] == row["choices"][0]["action"]):
                raise ValueError(f"invalid root action contrast {key}")
            if lookahead and (type(row.get("fallback")) is not bool or (row["fallback"] and row["alternate"] is not None)):
                raise ValueError(f"invalid search fallback {key}")
            roots[key] = row
            continue
        if "error" in row or not row.get("terminal") or row.get("truncated") or row.get("winner") not in ("p1", "p2", ""):
            raise ValueError(f"incomplete trajectory {row}")
        records = {"original": originals, "continuation": continuations}[kind]
        if row["id"] in records:
            raise ValueError(f"duplicate {kind} {row['id']}")
        records[row["id"]] = row

    expected = {f"{game}:{turn}:{replicate}:{arm}"
                for (game, turn), r in roots.items() if r["alternate"] is not None
                for replicate in replicates for arm in (0, 1)}
    if (games != originals.keys() or expected != continuations.keys()
            or end["failures"] or end["games"] != len(games) or end["branches"] != len(expected)):
        raise ValueError("trajectory IDs or counts differ from the fixed design")

    def score(game):
        return {"p1": 1.0, "p2": 0.0, "": 0.5}[game["winner"]]

    counts = {turn: Counter() for turn in turns}
    by_turn = {turn: [] for turn in turns}
    for game_id, game in originals.items():
        missing = [turn for turn in turns if (game_id, turn) not in roots]
        if missing != game["missing_turns"]:
            raise ValueError(f"incorrect missing root list for game {game_id}")
        for turn in turns:
            root = roots.get((game_id, turn))
            if root is not None and game["turn"] < turn:
                raise ValueError(f"root after terminal turn for game {game_id}")
            if root is None:
                counts[turn]["ended_before_turn" if game["turn"] < turn else "no_joint_request"] += 1
            elif root["alternate"] is None:
                counts[turn]["same_action" if lookahead else "one_legal_action"] += 1
            else:
                prefix = f"{game_id}:{turn}"
                delta = statistics.mean(
                    score(continuations[f"{prefix}:{replicate}:1"]) - score(continuations[f"{prefix}:{replicate}:0"])
                    for replicate in replicates
                )
                by_turn[turn].append(delta)
                counts[turn]["contrasts"] += 1

    results = {}
    for turn, deltas in by_turn.items():
        override_mean = statistics.mean(deltas) if lookahead and deltas else None
        if lookahead:
            deltas = deltas + [0.0] * counts[turn]["same_action"]
        n = len(deltas)
        mean = statistics.mean(deltas) if n else None
        radius = 1.96 * statistics.stdev(deltas) / math.sqrt(n) if n > 1 else None
        results[turn] = {"counts": dict(counts[turn]), "original_games": len(games),
                         "alternate_minus_baseline": mean,
                         "normal_ci95": [mean - radius, mean + radius] if radius is not None else None}
        if lookahead:
            results[turn].update(eligible_roots=n, fallback_roots=sum(r["fallback"] for r in roots.values()),
                                 override_only_delta=override_mean)
    root_traps = [key for key, record in continuations.items() if record.get("root_traps")]
    return {"status": "COMPLETE", "original_games": len(games), "continuations": len(expected),
            "by_turn": results, "rejections": sum(r["rejections"] for r in (*originals.values(), *continuations.values())),
            "root_trap_trajectories": len(root_traps),
            "roots_with_traps": len({key.rsplit(":", 2)[0] for key in root_traps})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    with args.records.open() as records:
        print(json.dumps(audit([json.loads(line) for line in records]), indent=2))


if __name__ == "__main__":
    main()
