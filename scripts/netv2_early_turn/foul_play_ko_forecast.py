"""Check a pre-action knockout-threat score on exact Foul Play replays."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from porygon.replay import StreamReplayer, choice_action, parse_choice, split_chunk, to_id
from porygon.v2.damage import DamageFeatures
from porygon.v2.encoder import encode
from porygon.v2.model import batch_to_tensors
from porygon.v2.spec import MON_NUM
from porygon.v2.tables import move_raw

from scripts.fastenv.audit_early_fp import read_block
from scripts.netv2_early_turn.early_ko import early_events
from scripts.netv2_early_turn.free_entry_features import ko_before_move


def extract(block, replays, *, own_tera_visible=False):
    with (block / "battles.jsonl").open() as stream:
        battles = {row["roomid"]: row for row in map(json.loads, stream)}
    with (block / "results.jsonl").open() as stream:
        focal = {row["battle"]: to_id(row["player"]) for row in map(json.loads, stream) if row["battle"]}
    assert battles.keys() == focal.keys()
    items, counts = [], Counter()
    with gzip.open(replays, "rt") as stream:
        for row in map(json.loads, stream):
            room = row["id"]
            assert row["ok"] and row["exact"] and row["end"] == "normal"
            original = battles.pop(room)
            seat = next(seat for seat, name in row["players"].items() if to_id(name) == focal[room])
            own = row["streams"][seat]
            replies = row["choices"][seat]
            _, events, _ = early_events(own, replies, seat)
            orders = {reply["chunk"]: reply["choice"] for reply in replies if reply["choice"]}
            replayer = StreamReplayer(row["players"][seat], 9, room)
            for index, chunk in enumerate(own):
                decision = replayer.feed(split_chunk(chunk))
                if replayer.battle.turn > 15:
                    break
                if decision is None or index not in orders or decision.kind != "turn" or decision.turn < 1:
                    continue
                order = orders[index]
                kind, _, event = parse_choice(order)
                if kind != "move" or event:
                    continue
                counts["ordinary_selected_moves"] += 1
                action, _, _ = choice_action(order, decision.request, replayer.battle)
                if action not in range(6, 10) or not decision.mask[action]:
                    counts["unmapped_orders"] += 1
                    counts["knockouts_on_unmapped_orders"] += decision.turn in events
                    continue
                items.append((original["pair"], room, decision.turn, action,
                              decision.turn in events, encode(replayer.battle, own_tera_visible=own_tera_visible)))
    assert not battles and len(items) + counts["unmapped_orders"] == counts["ordinary_selected_moves"]
    return items, dict(counts)


@torch.inference_mode()
def forecast(items):
    damage = DamageFeatures(9).eval()
    raw = move_raw(9)
    active_column = MON_NUM.index("active")
    hp_column = MON_NUM.index("hp_frac")
    for start in range(0, len(items), 64):
        batch = items[start:start + 64]
        data = {key: np.stack([item[-1][key] for item in batch]) for key in batch[0][-1]}
        output = damage(batch_to_tensors(data, "cpu"))
        matrix = output["move_vs"].numpy()
        speed = output["speed"].numpy()
        for idx, (pair, room, turn, action, ko, obs) in enumerate(batch):
            mons = obs["mon_num"]
            active = mons[:6, active_column].argmax()
            opponent = 6 + mons[6:, active_column].argmax()
            moves = obs["moves"][opponent]
            plausible = (obs["move_p"][opponent] >= 0.5) & np.isin(raw["category"][moves], (1, 2))
            priority = raw["priority"][moves] - raw["priority"][obs["moves"][active, action - 6]]
            danger = ko_before_move(matrix[idx, opponent, :, active], priority, speed[idx, opponent, active], plausible)
            yield {"pair": pair, "room": room, "turn": turn, "action": action,
                   "ko": ko, "hp": float(mons[active, hp_column]), "danger": danger}


def auc(label, score):
    positive = score[label]
    negative = np.sort(score[~label])
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    return float((left + right).sum() / (2 * len(positive) * len(negative)))


def summarize(rows, pairs):
    label = np.asarray([r["ko"] for r in rows])
    threat = np.asarray([r["danger"] for r in rows])
    health = -np.asarray([r["hp"] for r in rows])
    groups = [[index for index, r in enumerate(rows) if r["pair"] == pair] for pair in pairs]
    bootstrap = np.random.default_rng(8264891)
    differences = []
    for _ in range(2000):
        selected = bootstrap.integers(len(groups), size=len(groups))
        idx = [index for group in selected for index in groups[group]]
        y = label[idx]
        if y.any() and not y.all():
            differences.append(auc(y, threat[idx]) - auc(y, health[idx]))
    flag = threat >= 0.75
    threat_auc, hp_auc = auc(label, threat), auc(label, health)
    result = {"decisions": int(label.size), "knockouts": int(label.sum()),
              "flagged": int(flag.sum()), "knockouts_flagged": int((label & flag).sum()),
              "threat_auc": threat_auc, "hp_auc": hp_auc, "auc_difference": threat_auc - hp_auc,
              "auc_difference_ci95": np.percentile(differences, (2.5, 97.5)).tolist()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("replays", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    read_block(args.block, args.pairs)
    items, counts = extract(args.block, args.replays)
    rows = list(forecast(items))
    pairs = sorted({row["pair"] for row in rows})
    assert pairs == list(range(args.pairs))
    result = {"counts": counts, "pairs": len(pairs), "all": summarize(rows, pairs),
              "low_hp": summarize([row for row in rows if row["hp"] <= 0.35], pairs)}
    with gzip.open(args.records, "xt") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    print(json.dumps(result, indent=2, allow_nan=False))
