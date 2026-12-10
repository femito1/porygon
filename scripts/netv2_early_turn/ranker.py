"""Fit a small turn-five action ranker on paired outcomes and score fresh roots."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.netv2_early_turn.audit import audit, interval


def load(path):
    open_records = gzip.open if path.suffix == ".gz" else open
    with open_records(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    audit(rows)
    config = rows[0]
    if config.get("proposal") != "headroom" or config.get("ranker_features") != 1:
        raise ValueError(f"{path} needs a headroom run with ranker features")
    outcomes = {"p1": 1.0, "p2": 0.0, "": 0.5}
    trials = {row["id"]: outcomes[row["winner"]] for row in rows if row["kind"] == "continuation"}
    roots = []
    for row in rows:
        if row["kind"] != "root":
            continue
        prefix = f'{row["game"]}:5'
        n = len(row["candidates"])
        x = np.asarray(row["ranker_features"], dtype=np.float64)
        if x.shape != (n, 9) or not np.isfinite(x).all():
            raise ValueError(f"invalid features at root {prefix}")
        y = np.zeros(n) if n == 1 else np.mean([
            [trials[f"{prefix}:{rep}:{arm}"] for arm in range(n)]
            for rep in range(config["replicates"])
        ], axis=0)
        roots.append((x, y - y[0]))
    return config, roots


def fit(roots):
    # Each original battle gets the same total weight, regardless of candidate count.
    pairs = [(x[1:] - x[0], y[1:]) for x, y in roots if len(y) > 1]
    if not pairs:
        raise ValueError("no contrasted roots in the training set")
    x = np.concatenate([a / len(b)**0.5 for a, b in pairs])
    y = np.concatenate([b / len(b)**0.5 for _, b in pairs])
    return np.linalg.solve(x.T @ x + 4.0 * np.eye(x.shape[1]), x.T @ y)


def evaluate(weights, config, roots):
    missing = config["games"] - len(roots)
    ranker = [y[((x - x[0]) @ weights).argmax()] for x, y in roots] + [0.0] * missing
    greedy = [y[x[:, 0].argmax()] for x, y in roots] + [0.0] * missing
    return {
        "seed": config["seed"], "games": config["games"], "eligible_roots": len(roots),
        "opponent_sha256": config["sha256"][1],
        "ranker_over_raw": interval(ranker), "greedy_over_raw": interval(greedy),
        "ranker_over_greedy": interval([a - b for a, b in zip(ranker, greedy, strict=True)]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("holdout", type=Path, nargs="+")
    args = parser.parse_args()
    config, train = load(args.train)
    weights = fit(train)
    seeds = {config["seed"]}
    results = []
    for path in args.holdout:
        test_config, roots = load(path)
        if test_config["seed"] in seeds or test_config["sha256"][0] != config["sha256"][0]:
            raise ValueError("holdouts need distinct seeds and the same focal checkpoint")
        seeds.add(test_config["seed"])
        results.append(evaluate(weights, test_config, roots))
    print(json.dumps({"train_seed": config["seed"], "train_games": config["games"],
                      "weights": weights.tolist(), "holdouts": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
