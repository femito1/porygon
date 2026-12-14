"""Fit and evaluate a first-person rule for switching to the planned replacement."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.netv2_early_turn.early_ko import paired_interval
from scripts.netv2_early_turn.free_entry import SCORE, audit
from scripts.netv2_early_turn.free_entry_features import FEATURES, mechanics_switch


FOCAL = "de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6"
CURRENT = "ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3"
OLDER = "23593a3138cd17a5a010e42ca9cca1604b4ee98081e64df1c4ee7f49533886cd"
PANEL = {"train": (8264887, 512, CURRENT), "primary": (8264888, 640, CURRENT),
         "shift": (8264889, 512, OLDER)}


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    summary = audit(rows)
    config = rows[0]
    if not config.get("tactical_features"):
        raise ValueError(f"{path} lacks first-person tactical features")
    roots = [row for row in rows if row["kind"] == "screen" and "opponent" in row]
    continuation = {row["id"]: row for row in rows if row["kind"] == "continuation"}
    records = []
    for root in roots:
        differences = []
        for rep in range(config["replicates"]):
            key = f'{root["game"]}:{root["turn"]}:{rep}'
            stay, switch = (continuation[f"{key}:{arm}"] for arm in (0, 1))
            seed = np.random.SeedSequence(config["seed"], spawn_key=(2, root["game"], root["turn"], rep))
            expected = np.random.default_rng(seed).integers(0, 65536, size=4).tolist()
            assert stay["root_seed"] == switch["root_seed"] == expected
            differences.append(SCORE[switch["winner"]] - SCORE[stay["winner"]])
        records.append((root["features"], sum(differences) / config["replicates"]))
    return config, summary, records


def matrix(records):
    return np.asarray([[features[name] for name in FEATURES] for features, _ in records])


def fit(records):
    x = matrix(records)
    y = np.asarray([delta for _, delta in records])
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.10)
    z = (x - center) / scale
    intercept = y.mean()
    weights = np.linalg.solve(z.T @ z + 24 * np.eye(len(FEATURES)), z.T @ (y - intercept))
    return center, scale, intercept, weights


def evaluate(model, config, records):
    center, scale, intercept, weights = model
    delta = np.asarray([value for _, value in records])
    missing = config["games"] - delta.size
    predictions = intercept + ((matrix(records) - center) / scale) @ weights
    choices = {
        "ridge": predictions >= 0.04,
        "mechanics": np.asarray([mechanics_switch(features) for features, _ in records]),
        "switch_all": np.ones(delta.size, dtype=bool),
    }
    result = {"games": config["games"], "eligible_roots": delta.size, "rules": {}}
    for name, mask in choices.items():
        gains = (delta * mask).tolist() + [0.0] * missing
        summary = paired_interval(gains)
        summary.update(switches=int(mask.sum()),
                       coverage_matched_random_gain=float(delta.sum() * mask.mean() / config["games"]))
        result["rules"][name] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("primary", type=Path)
    parser.add_argument("shift", type=Path)
    args = parser.parse_args()
    panels = {}
    for name, (seed, games, foe) in PANEL.items():
        config, summary, records = load(getattr(args, name))
        assert (config["seed"], config["games"], config["replicates"], config["sha256"]) == (
            seed, games, 8, [FOCAL, foe]
        )
        assert records and summary["continuations"] == 16 * len(records)
        panels[name] = (config, records)
    model = fit(panels["train"][1])
    primary = evaluate(model, *panels["primary"])
    shift = evaluate(model, *panels["shift"])
    first, second = primary["rules"]["ridge"], shift["rules"]["ridge"]
    if first["estimate"] >= 0.005 and first["ci95"][0] > 0 and second["estimate"] > 0:
        decision = "ADVANCE"
    elif first["ci95"][1] < 0.005:
        decision = "STOP"
    else:
        decision = "UNRESOLVED"
    center, scale, intercept, weights = model
    print(json.dumps({"decision": decision, "train_roots": len(panels["train"][1]),
                      "fit": {"features": FEATURES, "center": center.tolist(), "scale": scale.tolist(),
                              "intercept": float(intercept), "weights": weights.tolist()},
                      "primary": primary, "shift": shift}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
