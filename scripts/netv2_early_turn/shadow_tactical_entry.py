"""Check intervention coverage on exact external matches without changing their actions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from porygon.v2.damage import DamageFeatures
from porygon.v2.model import batch_to_tensors, load
from porygon.v2.spec import MON_NUM, fields

from scripts.fastenv.audit_early_fp import read_block
from scripts.netv2_early_turn.foul_play_ko_forecast import extract
from scripts.netv2_early_turn.free_entry import HP_LIMIT, TURNS
from scripts.netv2_early_turn.free_entry_features import FEATURES, mechanics_switch, tactical_features
from scripts.netv2_early_turn.tactical_free_entry import FOCAL


@torch.inference_mode()
def screen(items, model, fit):
    assert fit["features"] == list(FEATURES)
    center = np.asarray(fit["center"])
    scale = np.asarray(fit["scale"])
    weights = np.asarray(fit["weights"])
    assert center.shape == scale.shape == weights.shape == (len(FEATURES),)
    assert np.isfinite(np.concatenate([center, scale, weights])).all() and (scale > 0).all()
    feature_fields = {key: (dtype, shape) for key, (shape, dtype) in fields(9).items()}
    damage = DamageFeatures(9).eval()
    active_col = MON_NUM.index("active")
    hp_col = MON_NUM.index("hp_frac")
    considered = set()
    for pair, room, turn, sampled, _, obs in items:
        if room in considered or turn not in TURNS:
            continue
        own = obs["mon_num"][:6]
        if own[own[:, active_col].argmax(), hp_col] > HP_LIMIT:
            continue
        switches = np.flatnonzero(obs["action_mask"][:6])
        if not len(switches):
            continue
        considered.add(room)
        tensors = batch_to_tensors({key: item[None, ...] for key, item in obs.items()}, "cpu")
        logits = model(tensors, aux=False)["logits"][0].numpy().astype(np.float64) / 0.5
        replacement = int(switches[logits[switches].argmax()])
        features = tactical_features(damage, feature_fields, obs, "cpu", sampled, replacement,
                                     logits[replacement] - logits[sampled])
        vector = np.asarray([features[name] for name in FEATURES])
        prediction = float(fit["intercept"] + ((vector - center) / scale) @ weights)
        yield {"pair": pair, "room": room, "turn": turn, "recorded_move": sampled, "switch": replacement,
               "features": features, "predicted_advantage": prediction, "would_switch": prediction >= 0.04,
               "mechanics_would_switch": mechanics_switch(features)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("replays", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    read_block(args.block, args.pairs)
    with args.model.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == FOCAL
    model = load(args.model, "cpu")
    fit = json.loads(args.fit.read_text())
    items, counts = extract(args.block, args.replays)
    rows = list(screen(items, model, fit))
    with args.records.open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    summary = {"games": 2 * args.pairs, "first_eligible_requests": len(rows),
               "ridge_switches": sum(row["would_switch"] for row in rows),
               "mechanics_switches": sum(row["mechanics_would_switch"] for row in rows),
               "eligible_by_turn": Counter(row["turn"] for row in rows),
               "orders": counts, "fit_sha256": hashlib.sha256(args.fit.read_bytes()).hexdigest()}
    print(json.dumps(summary, indent=2, allow_nan=False))
