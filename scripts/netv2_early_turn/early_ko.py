"""Audit early direct knockouts against accepted choices in exact Showdown replays."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import statistics

from scripts.fastenv.audit_early_fp import norm, read_block, records


CUTOFF = 15
SEATS = ("p1", "p2")


def early_events(stream, replies, side):
    actor = f"{side}a: "
    opponent = "p2a: " if side == "p1" else "p1a: "
    choices = {reply["chunk"]: reply["choice"] for reply in replies}
    turn = 0
    selected = set()
    attempted = set()
    early_ko = []
    first_faint = None
    attacker = None
    lethal_hit = None
    for index, chunk in enumerate(stream):
        for line in chunk.splitlines():
            if not line.startswith("|"):
                continue
            _, event, *fields = line.split("|")
            if event == "turn":
                turn = int(fields[0])
                if turn > CUTOFF:
                    return selected, early_ko, first_faint
                attacker = lethal_hit = None
            elif event == "request" and 1 <= turn <= CUTOFF and index in choices:
                request = json.loads(fields[0])
                order = choices[index]
                if request.get("active") and not request.get("forceSwitch") and order:
                    if order.startswith("move "):
                        selected.add(turn)
            elif event in {"move", "cant"}:
                if fields[0].startswith(actor):
                    attempted.add(turn)
                attacker = fields[0] if event == "move" else None
                lethal_hit = None
            elif event == "-damage" and (
                turn in selected
                and turn not in attempted
                and attacker is not None
                and attacker.startswith(opponent)
                and fields[0].startswith(actor)
                and fields[1] == "0 fnt"
                and not any(tag.startswith("[from]") for tag in fields[2:])
            ):
                lethal_hit = fields[0]
            elif event == "faint":
                if first_faint is None:
                    first_faint = {"turn": turn, "side": fields[0][:2]}
                if fields[0] == lethal_hit:
                    early_ko.append(turn)
                lethal_hit = None
    return selected, early_ko, first_faint


def paired_interval(values):
    mean = statistics.mean(values)
    radius = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return {"estimate": mean, "ci95": [mean - radius, mean + radius]}


def audit(block, replays, pairs):
    read_block(block, pairs)
    outcomes = {row["roomid"]: row for row in records(block / "battles.jsonl")}
    clients = {row["battle"]: row for row in records(block / "results.jsonl") if row["battle"]}
    paired = {}
    totals = {"focal": Counter(), "foul_play": Counter()}
    event_turns = {"focal": Counter(), "foul_play": Counter()}
    open_file = gzip.open if replays.suffix == ".gz" else open
    with open_file(replays, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            room = row["id"]
            original = outcomes.pop(room)
            client = clients[room]
            player = next(side for side in SEATS if norm(original[side]) == norm(client["player"]))
            foe = next(side for side in SEATS if side != player)
            winner = row["players"].get(row["winner"], "")
            if not (
                row["ok"] and row["exact"] and row["end"] == "normal"
                and row["turns"] == original["turns"] == client["turns"]
                and norm(winner) == norm(original["winner"] or "")
                and all(norm(row["players"][side]) == norm(original[side]) for side in SEATS)
            ):
                raise ValueError(f"{room}: replay did not reproduce the logged battle")
            by_seat = [early_events(row["streams"][side], row["choices"][side], side) for side in (player, foe)]
            if by_seat[0][2] != by_seat[1][2]:
                raise ValueError(f"{room}: first-faint disagreement between views")
            paired[original["pair"], original["game"]] = tuple(bool(ko) for _, ko, _ in by_seat)
            for label, side, (selected, ko, first_faint) in zip(totals, (player, foe), by_seat, strict=True):
                totals[label]["games_without_selected_move"] += not selected
                totals[label]["selected_attacks_or_status_moves"] += len(selected)
                totals[label]["direct_ko_before_attempt"] += len(ko)
                totals[label]["games_with_direct_ko_before_attempt"] += bool(ko)
                totals[label]["games_with_first_faint"] += bool(first_faint and first_faint["side"] == side)
                totals[label]["early_ko_games_won"] += bool(ko) and row["winner"] == side
                totals[label]["early_ko_games_lost"] += bool(ko) and row["winner"] not in (side, "tie")
                event_turns[label].update(ko)
    if outcomes:
        raise ValueError(f"{len(outcomes)} battles are missing their exact replay")

    differences = [
        statistics.mean(paired[i, j][0] - paired[i, j][1] for j in (0, 1))
        for i in range(pairs)
    ]
    return {
        "games": len(paired), "pairs": pairs, "through_turn": CUTOFF,
        "counts": totals, "event_turns": event_turns,
        "game_incidence_focal_minus_foul_play": paired_interval(differences),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("replays", type=Path)
    parser.add_argument("--pairs", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.block, args.replays, args.pairs), indent=2))
