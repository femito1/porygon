"""Audit and compare first-turn knockout forecasts by original matchup."""
import argparse
import gzip
import json
from pathlib import Path
import statistics

from scripts.netv2_early_turn.audit import interval

MODELS = ("map", "mixture", "leadMixture")


def score(rows):
    if [row["pair"] for row in rows] != list(range(512)):
        raise ValueError("incomplete or duplicate matchup IDs")
    covered = [row for row in rows if row["candidates"] > 0]
    scores = {model: [] for model in MODELS}
    large_shifts = 0
    for row in covered:
        labels = row["truth"]
        if len(labels) != 8 or any(len(y) != 2 or any(v not in (0, 1) for v in y) for y in labels):
            raise ValueError(f"invalid labels in matchup {row['pair']}")
        for model in MODELS:
            probs = row[model]
            if len(probs) != 2 or not all(0 <= p <= 1 for p in probs):
                raise ValueError(f"invalid probabilities in matchup {row['pair']}")
            scores[model].append([
                statistics.mean((p - label[k])**2 for label in labels) for k, p in enumerate(probs)
            ])
        large_shifts += max(abs(a - b) for a, b in zip(row["map"], row["mixture"], strict=True)) >= .20

    def compare(candidate, reference):
        a, b = scores[candidate], scores[reference]
        columns = list(zip(*[[u[k] - v[k] for k in range(2)] for u, v in zip(b, a, strict=True)]))
        return {"opponent_faint": interval(columns[0]), "focal_faint": interval(columns[1]),
                "mean": interval([statistics.mean(pair) for pair in zip(*columns, strict=True)])}

    primary = compare("mixture", "map")
    mean, bounds = primary["mean"]
    return {
        "matchups": len(rows), "covered": len(covered), "large_shifts": large_shifts,
        "mixture_over_map": primary, "lead_over_mixture": compare("leadMixture", "mixture"),
        "decision": ("ADVANCE" if len(covered) / len(rows) >= .95 and mean >= .005 and bounds[0] > 0 else "HOLD"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    with gzip.open(args.records, "rt") as stream:
        print(json.dumps(score([json.loads(line) for line in stream]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
