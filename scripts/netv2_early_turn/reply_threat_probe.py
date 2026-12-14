"""Compare worst plausible and policy-weighted knockout threats on an exact replay corpus."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from porygon.v2.damage import DamageFeatures
from porygon.v2.model import batch_to_tensors, load
from porygon.v2.spec import FIELD_NUM, KM, MON_NUM
from porygon.v2.tables import move_raw

from scripts.fastenv.audit_early_fp import read_block
from scripts.netv2_early_turn.foul_play_ko_forecast import auc, extract
from scripts.netv2_early_turn.free_entry_features import ko_by_opponent_move


def scenario_risks(output, idx, active, foe, priority):
    return ko_by_opponent_move(output["move_vs"][idx, foe, :, active].numpy(), priority,
                               float(output["speed"][idx, foe, active]))


@torch.inference_mode()
def forecast(items, model):
    damage = DamageFeatures(9).eval()
    raw = move_raw(9)
    active_col = MON_NUM.index("active")
    tera_col = MON_NUM.index("terastallized")
    has_tera = FIELD_NUM.index("opp_used_tera")
    for start in range(0, len(items), 32):
        batch = items[start:start + 32]
        data = {key: np.stack([item[-1][key] for item in batch]) for key in batch[0][-1]}
        tensors = batch_to_tensors(data, "cpu")
        model_damage = model.damage_features(tensors)
        observed = model_damage if model_damage is not None else damage(tensors)
        output = model(tensors, dmg=model_damage)["aux"]
        probabilities = torch.softmax(output["opp_action"], dim=-1).numpy()
        positions, counterfactuals = [], []
        for idx, (_, _, _, action, _, obs) in enumerate(batch):
            active = obs["mon_num"][:6, active_col].argmax()
            foe = 6 + obs["mon_num"][6:, active_col].argmax()
            moves = obs["moves"][foe]
            priority = raw["priority"][moves] - raw["priority"][obs["moves"][active, action - 6]]
            plausible = (obs["move_p"][foe] >= 0.5) & np.isin(raw["category"][moves], (1, 2))
            regular = scenario_risks(observed, idx, active, foe, priority)
            positions.append((active, foe, priority, plausible, regular))
            if not obs["field_num"][has_tera]:
                tera_probs = obs["tera_p"][foe].copy()
                tera_probs[0] = 0
                for tera_type in np.argsort(-tera_probs, kind="stable")[:4]:
                    weight = float(tera_probs[tera_type])
                    if weight > 0:
                        counterfactuals.append((idx, tera_type, weight))

        deltas = np.zeros((len(batch), KM), dtype=np.float64)
        if counterfactuals:
            indices = [entry[0] for entry in counterfactuals]
            modified = {key: values[indices].copy() for key, values in data.items()}
            for k, (idx, tera_type, _) in enumerate(counterfactuals):
                foe = positions[idx][1]
                modified["tera"][k, foe] = tera_type
                modified["mon_num"][k, foe, tera_col] = 1
                modified["field_num"][k, has_tera] = 1
            simulated = damage(batch_to_tensors(modified, "cpu"))
            for k, (idx, _, weight) in enumerate(counterfactuals):
                active, foe, priority, _, regular = positions[idx]
                deltas[idx] += weight * (scenario_risks(simulated, k, active, foe, priority) - regular)
        for idx, (pair, room, turn, action, ko, obs) in enumerate(batch):
            active, _, _, plausible, regular = positions[idx]
            raw_weight = probabilities[idx, 7:7 + KM]
            tera_weight = probabilities[idx, 7 + KM:7 + 2 * KM]
            weighted = float((raw_weight + tera_weight) @ regular)
            yield {"pair": pair, "room": room, "turn": turn, "action": action, "ko": ko,
                   "hp": float(obs["mon_num"][active, MON_NUM.index("hp_frac")]),
                   "max_threat": float(regular[plausible].max(initial=0)),
                   "reply_weighted": weighted,
                   "reply_with_tera": float(np.clip(weighted + tera_weight @ deltas[idx], 0, 1))}


def compare(rows, pairs):
    y = np.asarray([row["ko"] for row in rows])
    fields = ("max_threat", "reply_weighted", "reply_with_tera")
    scores = {key: np.asarray([row[key] for row in rows]) for key in fields}
    briers = {key: float(np.mean((p - y)**2)) for key, p in scores.items()}
    groups = [[i for i, row in enumerate(rows) if row["pair"] == pair] for pair in pairs]
    rng = np.random.default_rng(8264898)
    intervals = {key: [] for key in fields[1:]}
    brier_gain = (scores["reply_weighted"] - y)**2 - (scores["reply_with_tera"] - y)**2
    brier_draws = []
    for _ in range(2000):
        idx = [i for group in rng.integers(len(groups), size=len(groups)) for i in groups[group]]
        if idx:
            brier_draws.append(float(brier_gain[idx].mean()))
        held_out = y[idx]
        if held_out.any() and not held_out.all():
            reference = auc(held_out, scores["max_threat"][idx])
            for key in fields[1:]:
                intervals[key].append(auc(held_out, scores[key][idx]) - reference)
    return {
        "decisions": len(y),
        "knockouts": int(y.sum()),
        "auc": {key: auc(y, p) for key, p in scores.items()},
        "brier": briers,
        "brier_gain_vs_reply_only": float(brier_gain.mean()),
        "brier_gain_ci95": np.percentile(brier_draws, (2.5, 97.5)).tolist(),
        "auc_difference_vs_max_ci95": {key: np.percentile(values, (2.5, 97.5)).tolist()
                                      for key, values in intervals.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("replays", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    read_block(args.block, args.pairs)
    with args.model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model = load(args.model, "cpu")
    if model.gen != 9 or getattr(model, "own_tera_visible", False):
        raise ValueError("Use the frozen Gen 9 model with the archived first-person observation spec")
    items, counts = extract(args.block, args.replays)
    rows = list(forecast(items, model))
    pairs = sorted({row["pair"] for row in rows})
    assert pairs == list(range(args.pairs))
    with gzip.open(args.records, "xt") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    result = {"model_sha256": digest, "counts": counts, "pairs": len(pairs), "all": compare(rows, pairs),
              "low_hp": compare([row for row in rows if row["hp"] <= 0.35], pairs)}
    print(json.dumps(result, indent=2, allow_nan=False))
