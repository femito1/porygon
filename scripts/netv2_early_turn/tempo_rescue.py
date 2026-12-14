"""Evaluate a priority or Tera response to a forecast knockout before acting."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

from scripts.netv2_early_turn.early_ko import early_events, paired_interval
from scripts.netv2_early_turn.free_entry import SCORE
from scripts.netv2_early_turn.free_entry_features import ko_by_opponent_move

RAW_RISK = 0.75
RESCUE_RISK = 0.25
MIN_DAMAGE = 0.18
MAX_DAMAGE_COST = 0.10
MOVE_REPLY_RISK = 0.20
TERA_REPLY_RISK = 0.45


def select_action(obs, sampled, model, layer, move, device, *, tera_only=False):
    import numpy as np
    import torch

    from porygon.v2.model import batch_to_tensors
    from porygon.v2.spec import KM, MON_NUM, v21_view

    if sampled not in range(6, 10):
        return None
    mons = obs["mon_num"]
    active = int(mons[:6, MON_NUM.index("active")].argmax())
    foe = 6 + int(mons[6:, MON_NUM.index("active")].argmax())
    attacks = obs["moves"][foe]
    plausible = (obs["move_p"][foe] >= 0.5) & np.isin(move["category"][attacks], (1, 2))
    if not plausible.any():
        return None
    arrays = {key: value[None, ...] for key, value in obs.items()}

    def evaluate(data):
        with torch.inference_mode():
            output = layer(batch_to_tensors(data, device))
        return output["move_vs"][0].cpu().numpy(), float(output["speed"][0, foe, active].item())

    def matchup(output, slot):
        matrix, speed = output
        own = obs["moves"][active, slot]
        priority = move["priority"][attacks] - move["priority"][own]
        return (ko_by_opponent_move(matrix[foe, :, active], priority, speed),
                float(matrix[active, slot, foe - 6, 3]))

    regular = evaluate(arrays)
    risks, raw_damage = matchup(regular, sampled - 6)
    before = float(risks[plausible].max())
    if before < RAW_RISK:
        return None
    legal = np.flatnonzero(obs["action_mask"])

    def qualified(output, start):
        candidates = []
        for action in legal[(legal >= start) & (legal < start + 4)]:
            slot = action - start
            if action == sampled or move["category"][obs["moves"][active, slot]] not in (1, 2):
                continue
            risk_each, damage = matchup(output, slot)
            risk = float(risk_each[plausible].max())
            if risk <= RESCUE_RISK and damage >= max(MIN_DAMAGE, raw_damage - MAX_DAMAGE_COST):
                candidates.append((risk, -damage, int(action)))
        return candidates

    choices = [] if tera_only else qualified(regular, 6)
    if not choices and obs["tera"][active] and any(22 <= a < 26 for a in legal):
        transformed = arrays["mon_num"].copy()
        transformed[0, active, MON_NUM.index("terastallized")] = 1
        choices = qualified(evaluate({**arrays, "mon_num": transformed}), 22)
        if tera_only:
            choices = [candidate for candidate in choices if candidate[2] == sampled + 16]
    if not choices:
        return None
    risk, neg_damage, action = min(choices)
    model_view = arrays if getattr(model, "own_tera_visible", False) else v21_view(arrays)
    with torch.inference_mode():
        aux = model(batch_to_tensors(model_view, device))["aux"]
        probability = torch.softmax(aux["opp_action"][0], dim=-1).cpu().numpy()
    attack_probability = probability[7:7 + KM] + probability[7 + KM:7 + 2 * KM]
    expected_risk = float(np.clip(attack_probability @ risks, 0, 1))
    return {"action": action, "before": before, "after": risk, "raw_damage": raw_damage,
            "alternative_damage": -neg_damage, "expected_risk": expected_risk}


def reply_filter(proposal):
    cutoff = TERA_REPLY_RISK if proposal["action"] >= 22 else MOVE_REPLY_RISK
    return proposal["expected_risk"] >= cutoff


def root_ko(turn, events):
    _, knockouts, _ = early_events(
        [f"|turn|{turn}", '|request|{"active":[{}]}', "\n".join(events)],
        [{"chunk": 1, "choice": "move 1"}], "p1")
    return turn in knockouts


def collect(args, host, nets, emit):
    import numpy as np

    from porygon.v2.damage import DamageFeatures
    from porygon.v2.tables import move_raw
    from scripts.netv2_early_turn.pilot import chunks, opponent_orders, play, rng, words

    layer = DamageFeatures(9).to(args.device).eval()
    move = move_raw(9)
    branches = []

    def on_root(state, choices, _):
        game, turn = state["id"], state["turn"]
        obs = next(request["obs"] for request in state["decisions"] if request["side"] == 0)
        arrays = {key: np.asarray(obs[key], dtype=dtype).reshape(shape)
                  for key, (dtype, shape) in host.fields.items()}
        sampled = choices[0]["action"]
        rescue = select_action(arrays, sampled, nets[0], layer, move, args.device, tera_only=args.tera_option)
        if rescue is None:
            return
        assert host.call("save-root", batch=[{"id": game, "root": state["root"]}]) == [{"id": game, "saved": True}]
        foes = opponent_orders(host, nets[1], args, state)
        emit({"kind": "root", "game": game, "turn": turn, "sampled": sampled, "rescue": rescue, "opponent": foes})
        orders = (sampled, rescue["action"], sampled) if args.tera_option else (sampled, rescue["action"])
        for rep, foe in enumerate(foes):
            for arm, action in enumerate(orders):
                branches.append({"id": f"{game}:{turn}:{rep}:{arm}", "root": state["root"],
                                 "seed": words(args.seed, 2, game, turn, rep),
                                 "choices": [{"side": 0, "action": action}, {"side": 1, "action": foe}]})

    for panel in chunks(list(range(args.games)), args.batch):
        cases = [{"id": game, "seed": words(args.seed, 0, game, 0),
                  "teamSeeds": [words(args.seed, 0, game, j) for j in (1, 2)]} for game in panel]
        policy = {(game, side): rng(args.seed, 1, game, side) for game in panel for side in (0, 1)}
        play(host, nets, args.device, host.call("new", batch=cases), policy, on_root,
             lambda outcome: emit({"kind": "original", **outcome}))

    def unexpected_root(*_):
        raise ValueError("Continuation generated an original root")

    for panel in chunks(branches, args.batch):
        inputs = {row["id"]: row for row in panel}
        policy = {(key, side): rng(args.seed, 3, *map(int, key.split(":")[:-1]), side)
                  for key in inputs for side in (0, 1)}

        def finish(outcome):
            case = inputs[outcome["id"]]
            emit({"kind": "continuation", **outcome, "seed": case["seed"], "choices": case["choices"]})

        restricted = {key for key in inputs if key.endswith(":2")} if args.tera_option else ()
        play(host, nets, args.device, host.call("fork", batch=panel), policy, unexpected_root, finish,
             lock_tera=restricted)
    emit({"kind": "end", "games": args.games, "continuations": len(branches)})


def audit(rows):
    from scripts.netv2_early_turn.pilot import words

    config, *body, end = rows
    assert config["kind"] == "config" and end["kind"] == "end"
    games, reps = config["games"], config["replicates"]
    assert end["games"] == games
    roots, originals, branches = {}, {}, {}
    for row in body:
        if row["kind"] == "root":
            game, turn, rescue = row["game"], row["turn"], row["rescue"]
            assert 0 <= game < games and 1 <= turn <= 15 and game not in roots
            assert len(row["opponent"]) == reps and row["sampled"] in range(6, 10)
            assert rescue["action"] != row["sampled"] and rescue["action"] in (*range(6, 10), *range(22, 26))
            assert 0 <= rescue["after"] <= RESCUE_RISK <= RAW_RISK <= rescue["before"] <= 1
            assert 0 <= rescue["expected_risk"] <= 1
            assert rescue["alternative_damage"] >= max(MIN_DAMAGE, rescue["raw_damage"] - MAX_DAMAGE_COST)
            roots[game] = row
        else:
            entries = {"original": originals, "continuation": branches}[row["kind"]]
            assert row["id"] not in entries and row["terminal"] and not row["truncated"] and row["winner"] in SCORE
            entries[row["id"]] = row
    assert set(originals) == set(range(games)) and len(branches) == end["continuations"] == 2 * len(roots) * reps
    counts = {name: [Counter(), Counter()] for name in ("score", "loss_before_25", "root_ko")}
    differences = {name: [0.0] * games for name in counts}
    maximum_only = {name: [0.0] * games for name in counts}
    for game in range(games):
        if game not in roots:
            continue
        entry = roots[game]
        turn = entry["turn"]
        assert originals[game]["turn"] >= turn
        sample = {name: [0.0, 0.0] for name in counts}
        for rep, foe in enumerate(entry["opponent"]):
            for arm, action in enumerate((entry["sampled"], entry["rescue"]["action"])):
                branch = branches.pop(f"{game}:{turn}:{rep}:{arm}")
                assert branch["seed"] == words(config["seed"], 2, game, turn, rep)
                assert branch["choices"] == [{"side": 0, "action": action}, {"side": 1, "action": foe}]
                assert branch["root_traps"] in ([], [1]) and branch["turn"] >= turn
                metrics = {"score": SCORE[branch["winner"]],
                           "loss_before_25": int(branch["turn"] < 25 and branch["winner"] == "p2"),
                           "root_ko": int(root_ko(turn, branch["root_events"]))}
                for name, found in metrics.items():
                    sample[name][arm] += found
                    counts[name][arm][found] += 1
        for name, (base, rescue) in sample.items():
            difference = rescue - base if name == "score" else base - rescue
            maximum_only[name][game] = 100 * difference / reps
            if reply_filter(entry["rescue"]):
                differences[name][game] = maximum_only[name][game]
    assert not branches
    intervals = {name: paired_interval(deltas) for name, deltas in differences.items()}
    score = intervals["score"]
    if score["ci95"][1] < 0.50:
        verdict = "STOP"
    elif score["ci95"][0] > 0 and score["estimate"] >= 0.50 and intervals["root_ko"]["ci95"][0] > 0:
        verdict = "ADVANCE"
    else:
        verdict = "UNRESOLVED"
    return {"verdict": verdict, "originals": games, "roots": len(roots),
            "tera_roots": sum(r["rescue"]["action"] >= 22 for r in roots.values()),
            "reply_filtered_roots": sum(reply_filter(r["rescue"]) for r in roots.values()),
            "reply_filtered_tera_roots": sum(reply_filter(r["rescue"]) and r["rescue"]["action"] >= 22
                                             for r in roots.values()),
            "continuations": end["continuations"], "counts_by_arm_for_all_roots": counts,
            "all_originals_pp": intervals,
            "maximum_only_all_originals_pp": {name: paired_interval(values) for name, values in maximum_only.items()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--focal", type=Path)
    cli.add_argument("--opponent", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--games", type=int)
    cli.add_argument("--replicates", type=int, default=8)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--tera-option", action="store_true")
    args = cli.parse_args()
    if args.audit:
        opener = gzip.open if args.audit.suffix == ".gz" else open
        with opener(args.audit, "rt") as stream:
            rows = list(map(json.loads, stream))
        if rows[0].get("tera_option"):
            from scripts.netv2_early_turn.tera_option import audit_option

            print(json.dumps(audit_option(rows), indent=2))
        else:
            print(json.dumps(audit(rows), indent=2))
        return
    if None in (args.focal, args.opponent, args.out, args.seed, args.games):
        cli.error("Collection requires both checkpoints, an output path, seed, and game count")
    if args.seed < 0 or args.games < 2 or args.replicates < 1 or args.batch < 1:
        cli.error("Use a nonnegative seed, at least two games, and positive replicate and batch counts")
    from porygon.v2.model import load
    from scripts.netv2_early_turn.pilot import HOST, Host

    hashes = []
    for path in (args.focal, args.opponent):
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    nets = tuple(load(path, args.device) for path in (args.focal, args.opponent))
    assert all(net.gen == 9 for net in nets)
    with args.out.open("x") as output:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
        emit({"kind": "config", "games": args.games, "replicates": args.replicates,
              "seed": args.seed, "sha256": hashes, "tera_option": args.tera_option})
        with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                collect(args, Host(proc, True, early_joint=True), nets, emit)
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if proc.returncode:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
