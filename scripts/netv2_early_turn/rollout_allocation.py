"""Estimate the precision of different draw counts using a complete paired pilot."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from scripts.netv2_early_turn.free_entry import SCORE, audit


def estimate(path):
    with gzip.open(path, "rt") as stream:
        traces = [json.loads(line) for line in stream]
    audit(traces)
    config = traces[0]
    n, draws = config["games"], config["replicates"]
    if draws < 2:
        raise ValueError("At least two draws per root are needed to estimate within-root variance")
    originals = {row["id"]: row for row in traces if row["kind"] == "original"}
    branches = {row["id"]: row for row in traces if row["kind"] == "continuation"}
    roots = [row for row in traces if row["kind"] == "screen" and "opponent" in row]
    scores = np.zeros((n, draws))
    added_turns = np.zeros(n)
    for root in roots:
        game, turn = root["game"], root["turn"]
        for rep in range(draws):
            key = f"{game}:{turn}:{rep}"
            a, b = (branches[f"{key}:{arm}"] for arm in (0, 1))
            scores[game, rep] = SCORE[b["winner"]] - SCORE[a["winner"]]
            added_turns[game] += (a["turn"] - turn) + (b["turn"] - turn)

    within = scores.var(axis=1, ddof=1)
    means = scores.mean(axis=1)
    original_turns = np.asarray([originals[i]["turn"] for i in range(n)])
    baseline_cost = float(original_turns.mean())
    draw_cost = float(added_turns.mean() / draws)
    budget = float(original_turns.sum() + added_turns.sum())
    noise = float(within.mean())
    between = max(0.0, float(means.var(ddof=1)) - noise / draws)
    if noise + between == 0:
        raise ValueError("Observed outcomes have no variation to allocate")
    estimates = []
    for m in (1, 2, 3, 4, 6, 8, 12, 16):
        count = math.floor(budget / (baseline_cost + draw_cost * m))
        if count < 2:
            continue
        half_width = 1.96 * math.sqrt((between + noise / m) / count)
        estimates.append({"replicates": m, "originals": count, "projected_half_width_pp": 100 * half_width})

    indices = np.random.default_rng(8264897).integers(n, size=(2000, n))
    noise_bs = within[indices].mean(axis=1)
    between_bs = np.maximum(0.0, means[indices].var(axis=1, ddof=1) - noise_bs / draws)
    original_bs = original_turns[indices].mean(axis=1)
    draw_bs = added_turns[indices].mean(axis=1) / draws
    base_var = (between_bs + noise_bs / draws) * (original_bs + draw_bs * draws)
    supported = base_var > 0
    relative = {}
    for m in (2, 4):
        var = (between_bs + noise_bs / m) * (original_bs + draw_bs * m)
        relative[str(m)] = np.quantile(np.sqrt(var[supported] / base_var[supported]), (0.025, 0.5, 0.975)).tolist()

    baseline_variance = between + noise / draws
    return {"observed_originals": n, "observed_reps": draws, "eligible_originals": len(roots),
            "budget_turns": budget, "mean_original_turns": baseline_cost,
            "per_rep_added_turns_per_original": draw_cost,
            "within_root_noise_over_all_originals": noise, "between_root_variance": between,
            "optimal_replicates_point": math.sqrt(noise * baseline_cost / (between * draw_cost))
            if between * draw_cost > 0 else None,
            "estimates": estimates, "bootstrap_relative_to_observed": relative,
            "approximate_originals_for_80pct_power": {
                f"{target * 100:g}_pp": math.ceil((1.96 + 0.84)**2 * baseline_variance / target**2)
                for target in (0.005, 0.01, 0.015)
            }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    print(json.dumps(estimate(parser.parse_args().records), indent=2, allow_nan=False))
