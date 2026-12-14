"""Estimate the precision of assigning terminal draws using first-person features."""

import argparse
import gzip
import heapq
import json
from pathlib import Path

import numpy as np

from scripts.netv2_early_turn.free_entry import SCORE, audit
from scripts.netv2_early_turn.free_entry_features import FEATURES


def panel(path):
    with gzip.open(path, "rt") as stream:
        rows = list(map(json.loads, stream))
    summary = audit(rows)
    config = rows[0]
    assert config["replicates"] == 8 and config["tactical_features"]
    branches = {row["id"]: row for row in rows if row["kind"] == "continuation"}
    roots = [row for row in rows if row["kind"] == "screen" and "opponent" in row]
    features, differences, effort = [], [], []
    for row in roots:
        n = f'{row["game"]}:{row["turn"]}'
        features.append([row["features"][key] for key in FEATURES])
        delta, turns = [], []
        for i in range(8):
            stay, switch = (branches[f"{n}:{i}:{arm}"] for arm in (0, 1))
            delta.append(SCORE[switch["winner"]] - SCORE[stay["winner"]])
            turns.append(stay["turn"] + switch["turn"] - 2 * row["turn"])
        differences.append(delta)
        effort.append(turns)
    assert summary["continuations"] == 16 * len(roots)
    return config["games"], np.asarray(features), np.asarray(differences), np.asarray(effort)


def allocate(predict, target):
    """Allocate integer draws by marginal reduction in variance at equal draw cost."""
    counts = np.full(len(predict), 2, dtype=int)
    marginal = [(-v / 6, i) for i, v in enumerate(predict)]
    heapq.heapify(marginal)
    for _ in range((target - 2) * len(predict)):
        _, index = heapq.heappop(marginal)
        counts[index] += 1
        if counts[index] < 8:
            n = counts[index]
            heapq.heappush(marginal, (-predict[index] / (n * (n + 1)), index))
    assert counts.sum() == target * len(predict)
    return counts


def evaluate(total, prediction, outcomes, turns, seed):
    n = len(outcomes)
    sample_variance = outcomes.var(axis=1, ddof=1)
    sample_mean = outcomes.mean(axis=1)
    effort = turns.mean(axis=1)

    def measure(indices):
        counts = allocate(prediction[indices], 4)
        noise = sample_variance[indices]
        fixed, adaptive = np.mean(noise / 4), np.mean(noise / counts)
        observed = np.concatenate([sample_mean[indices], np.zeros(total - n)])
        root_variance = max(0.0, observed.var(ddof=1) - n / total * np.mean(noise / 8))
        power_ratio = ((root_variance + n / total * adaptive) /
                       (root_variance + n / total * fixed))
        return adaptive / fixed, power_ratio, np.sum(counts * effort[indices]) / np.sum(4 * effort[indices])

    values = measure(np.arange(n))
    rng = np.random.default_rng(seed)
    bootstrap = np.asarray([measure(rng.integers(n, size=n)) for _ in range(2000)])
    return {"eligible_roots": n, "originals": total, "draw_budget": n * 4,
            "allocated_draws_histogram": np.bincount(allocate(prediction, 4), minlength=9).tolist(),
            **{name: {"ratio": float(value),
                      "ci95": np.percentile(bootstrap[:, i], [2.5, 97.5]).tolist()}
               for i, (name, value) in enumerate(zip(("within_root_variance", "total_variance", "turn_cost"),
                                                      values, strict=True))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "primary", "shift"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    _, x, samples, _ = panel(args.train)
    target = samples.var(axis=1, ddof=1)
    center, scale = x.mean(0), np.maximum(x.std(0), 0.10)
    z = (x - center) / scale
    intercept = target.mean()
    weight = np.linalg.solve(z.T @ z + 24 * np.eye(x.shape[1]), z.T @ (target - intercept))
    output = {"trained_roots": len(x), "mean_train_variance": float(intercept), "test": {}}
    for name, seed in (("primary", 8264913), ("shift", 8264914)):
        total, x, samples, turns = panel(getattr(args, name))
        predicted = (intercept + ((x - center) / scale) @ weight).clip(0.02, 1)
        output["test"][name] = evaluate(total, predicted, samples, turns, seed)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
