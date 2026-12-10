"""Audit exact team swaps and score paired Porygon versus PSBot matches."""
import argparse
import json
import math
import statistics
from pathlib import Path


def score(rows, clients, pairs):
    groups = {(r["pair"], r["game"]): r for r in rows}
    expected = {(i, g) for i in range(pairs) for g in (0, 1)}
    if set(groups) != expected or len(rows) != len(expected) or len({r["roomid"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate battle records")
    focal, opponent = "porygonraw", "psbotraw"
    outcomes = {focal: 1, opponent: 0, "": 0.5}
    scores = []
    for i in range(pairs):
        a, b = (groups[i, g] for g in (0, 1))
        if any({r["p1"], r["p2"]} != {focal, opponent} or r["winner"] not in outcomes
               for r in (a, b)):
            raise ValueError(f"unexpected player or winner in pair {i}")
        team_by_player = [{r["p1"]: r["p1team"], r["p2"]: r["p2team"]} for r in (a, b)]
        first, second = team_by_player
        if not (first[focal] == second[opponent] and first[opponent] == second[focal]):
            raise ValueError(f"teams did not swap in pair {i}")
        scores.append((outcomes[a["winner"]] + outcomes[b["winner"]]) / 2)
    for name, client in zip((focal, opponent), clients, strict=True):
        wins = sum(r["winner"] == name for r in rows)
        ties = sum(r["winner"] == "" for r in rows)
        if ((client["player"], client["games"], client["wins"], client["ties"], client["losses"])
                != (name, 2 * pairs, wins, ties, 2 * pairs - wins - ties)):
            raise ValueError(f"client results disagree with server for {name}")
        if client["policy_decisions"] < 1 or (client["invalid_choices"] + client.get("random_fallbacks", 0)
                                                > 0.01 * client["policy_decisions"]):
            raise ValueError(f"excessive invalid decisions for {name}")
    mean = statistics.mean(scores)
    radius = 1.96 * statistics.stdev(scores) / math.sqrt(pairs)
    return {"pairs": pairs, "porygon_score": mean, "paired_normal_ci95": [mean - radius, mean + radius],
            "clients": clients}


def compare(rows, reference):
    indexed = {(r["pair"], r["game"]): r for r in reference}
    keys = {(r["pair"], r["game"]) for r in rows}
    if indexed.keys() != keys or len(reference) != len(keys):
        raise ValueError("reference does not have the same distinct pair and game IDs")
    outcomes = {"porygonraw": 1, "psbotraw": 0, "": 0.5}
    deltas = [[] for _ in range(len(keys) // 2)]
    for row in rows:
        pair = row["pair"]
        before = indexed[pair, row["game"]]
        if any(row[key] != before[key] for key in ("p1", "p2", "p1team", "p2team")):
            raise ValueError(f"reference team or seat differs in pair {pair} game {row['game']}")
        deltas[pair].append(outcomes[row["winner"]] - outcomes[before["winner"]])
    differences = [statistics.mean(pair) for pair in deltas]
    mean = statistics.mean(differences)
    radius = 1.96 * statistics.stdev(differences) / math.sqrt(len(differences))
    low, high = mean - radius, mean + radius
    return {"delta": mean, "paired_normal_ci95": [low, high],
            "decision": "ADVANCE" if mean >= 0.02 and low > 0 else "REGRESSION" if high < 0 else "INCONCLUSIVE"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pairs", type=int)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs are required")
    d = args.directory
    rows = [json.loads(line) for line in (d / "battles.jsonl").read_text().splitlines()]
    clients = [json.loads((d / f"{name}.log").read_text().splitlines()[-1]) for name in ("porygon", "psbot")]
    result = score(rows, clients, args.pairs)
    if args.reference:
        reference = [json.loads(line) for line in args.reference.read_text().splitlines()]
        result["comparison"] = compare(rows, reference)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
