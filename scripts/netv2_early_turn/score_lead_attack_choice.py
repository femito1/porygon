"""Compare modal and mixed-set attack choices on the disjoint outcome rolls."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics

from scripts.netv2_early_turn.audit import interval


def score(rows):
    if [row["pair"] for row in rows] != list(range(512)):
        raise ValueError("incomplete or duplicate matchup IDs")
    deltas = {"mixture_over_map": [], "mixture_over_heuristic": [], "map_over_heuristic": []}
    counts = Counter()
    for row in rows:
        counts[row["status"]] += 1
        if row["status"] == "covered":
            if (len(row["attacks"]) != 2 or len(set(row["attacks"])) != 2 or len(row["truth"]) != 2
                    or any(len(rolls) != 4 or not all(0 <= v <= 1 for v in rolls) for rolls in row["truth"])):
                raise ValueError(f"invalid paired outcomes in matchup {row['pair']}")
            if any(len(row[model]) != 2 or not all(0 <= v <= 1 for v in row[model])
                   for model in ("map", "mixture")):
                raise ValueError(f"invalid forecasts in matchup {row['pair']}")
            modal = int(row["map"][1] > row["map"][0])
            mixed = int(row["mixture"][1] > row["mixture"][0])
            counts["disagreement"] += modal != mixed
            values = [statistics.mean(rolls) for rolls in row["truth"]]
            raw, modal, mixed = values[0], values[modal], values[mixed]
        elif row["status"] in ("one_move", "no_set"):
            raw = modal = mixed = 0
        else:
            raise ValueError(f"unexpected status in matchup {row['pair']}")
        deltas["mixture_over_map"].append(mixed - modal)
        deltas["mixture_over_heuristic"].append(mixed - raw)
        deltas["map_over_heuristic"].append(modal - raw)
    estimates = {name: interval(d) for name, d in deltas.items()}
    mean, bounds = estimates["mixture_over_map"]
    decision = "ADVANCE" if mean >= .005 and bounds[0] > 0 and estimates["mixture_over_heuristic"][0] > 0 else "HOLD"
    return {"matchups": len(rows), "counts": counts, **estimates, "decision": decision}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    with gzip.open(args.records, "rt") as stream:
        print(json.dumps(score([json.loads(line) for line in stream]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
