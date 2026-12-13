"""Recount cumulative wins and losses on paired team swaps, using every game."""

import csv
import gzip
import json
import math
import statistics
import sys
from itertools import product


SCORES = {"win": 1, "tie": 0.5, "loss": 0}


def metric(raw, early):
    differences = [b - a for a, b in zip(raw, early, strict=True)]
    mean = statistics.mean(differences)
    radius = 1.96 * statistics.stdev(differences) / math.sqrt(len(differences))
    return {
        "raw": statistics.mean(raw),
        "early_search": statistics.mean(early),
        "early_minus_raw": mean,
        "ci95": [mean - radius, mean + radius],
    }


def load(path):
    with gzip.open(path, "rt", newline="") as stream:
        outcomes = {}
        for row in csv.DictReader(stream):
            key = tuple(int(row[name]) for name in ("arm", "block", "pair", "game"))
            turns = int(row["turns"])
            status = row["outcome"]
            if key in outcomes or turns < 0 or status not in SCORES:
                raise ValueError(f"Invalid outcome row {row}")
            outcomes[key] = turns, status
    planned = set(product((1, 2), range(1, 11), range(100), (0, 1)))
    if set(outcomes) != planned:
        raise ValueError("Unexpected or missing game IDs in the fixed sample")
    return outcomes


def recount(outcomes):
    pairs = list(product(range(1, 11), range(100)))

    def summary(endpoint):
        return metric(*(
            [
                statistics.mean(endpoint(*outcomes[arm, block, pair, game]) for game in (0, 1))
                for block, pair in pairs
            ]
            for arm in (1, 2)
        ))

    result = {
        "status": "RETROSPECTIVE",
        "pairs_per_arm": len(pairs),
        "games_per_arm": 2 * len(pairs),
        "terminal_score": summary(lambda turns, outcome: SCORES[outcome]),
        "mean_turns": summary(lambda turns, outcome: turns),
    }
    for cut in (16, 25):
        at_cut = {
            status: summary(lambda turns, outcome: turns < cut and outcome == status)
            for status in SCORES
        }
        at_cut["still_running"] = summary(lambda turns, outcome: turns >= cut)
        for status in ("win", "loss"):
            at_cut[f"{status}_at_or_after_cut"] = summary(
                lambda turns, outcome: turns >= cut and outcome == status
            )
        for arm in ("raw", "early_search"):
            assert math.isclose(sum(at_cut[k][arm] for k in (*SCORES, "still_running")), 1.0)
        result[f"before_turn_{cut}"] = at_cut
    return result


if __name__ == "__main__":
    print(json.dumps(recount(load(sys.argv[1])), indent=2))
