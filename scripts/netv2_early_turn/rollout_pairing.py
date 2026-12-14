"""Measure within-root sampling variance under two ways of pairing policy draws."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.netv2_early_turn.early_ko import paired_interval
from scripts.netv2_early_turn.free_entry import SCORE, audit


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    audit(rows)
    config = rows[0]
    originals = [row for row in rows if row["kind"] in ("original", "screen")]
    branches = {row["id"]: row for row in rows if row["kind"] == "continuation"}
    roots = [row for row in originals if "opponent" in row]
    diffs = []
    for row in roots:
        samples = []
        for rep in range(config["replicates"]):
            key = f'{row["game"]}:{row["turn"]}:{rep}'
            stay, switch = (branches[f"{key}:{arm}"] for arm in (0, 1))
            seed = np.random.SeedSequence(config["seed"], spawn_key=(2, row["game"], row["turn"], rep))
            assert stay["root_seed"] == switch["root_seed"] == np.random.default_rng(seed).integers(
                0, 65536, size=4
            ).tolist()
            samples.append(SCORE[switch["winner"]] - SCORE[stay["winner"]])
        diffs.append(samples)
    return config, originals, np.asarray(diffs)


def evaluate(sequence, request):
    config_a, original_a, a = load(sequence)
    config_b, original_b, b = load(request)
    assert config_b.pop("request_rng") is True and config_a == config_b
    assert (config_a["seed"], config_a["games"], config_a["replicates"]) == (8264894, 192, 12)
    assert config_a["sha256"] == ["b7957be4c74dd37fc41892706c250d47f6a110558621e7f813e0ad9a9124001b"] * 2
    assert original_a == original_b and a.shape == b.shape and len(a) > 1
    va, vb = a.var(axis=1, ddof=1), b.var(axis=1, ddof=1)
    indices = np.random.default_rng(8264896).integers(len(a), size=(2000, len(a)))
    denominator = va[indices].mean(axis=1)
    supported = denominator > 0
    ratios = vb[indices[supported]].mean(axis=1) / denominator[supported]
    bounds = np.percentile(ratios, (2.5, 97.5)).tolist()
    ratio = float(vb.mean() / va.mean())
    missing = [0.0] * (config_a["games"] - len(a))
    return {
        "decision": "ADVANCE" if ratio <= 0.85 and bounds[1] < 1 else "UNRESOLVED",
        "originals": config_a["games"], "roots": len(a), "paired_draws_per_root": a.shape[1],
        "within_root_variance": {"sequence": float(va.mean()), "request": float(vb.mean())},
        "variance_ratio": ratio, "ci95": bounds,
        "switch_minus_stay": {"sequence": paired_interval(a.mean(axis=1).tolist() + missing),
                              "request": paired_interval(b.mean(axis=1).tolist() + missing)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.sequence, args.request), indent=2, allow_nan=False))
