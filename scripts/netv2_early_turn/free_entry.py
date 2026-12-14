"""Compare staying with a possible free entry against switching to the same replacement."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from scripts.netv2_early_turn.early_ko import paired_interval
from scripts.netv2_early_turn.free_entry_features import FEATURES, tactical_features


HP_LIMIT = 0.35
TURNS = (5, 10, 15)
SCORE = {"p1": 1, "p2": 0, "": 0.5}
REPLACEMENT_STATUSES = {"used", "unavailable", "no_faint", "rejected", "terminal_before_replacement"}


def eligible(screen):
    return screen["hp"] <= HP_LIMIT and 6 <= screen["stay"] < 10 and screen["switch"] is not None


def request_stream(seed):
    from porygon.v2.spec import FIELD_NUM
    from scripts.netv2_early_turn.pilot import rng

    force_switch = FIELD_NUM.index("force_switch")
    ordinal = Counter()

    def stream(branch_id, side, turn, obs):
        game, root, rep, _ = map(int, branch_id.split(":"))
        forced = int(bool(obs["field_num"][force_switch]))
        key = branch_id, side, turn, forced
        attempt = ordinal[key]
        ordinal[key] += 1
        return rng(seed, 8, game, root, rep, side, turn, forced, attempt)

    return stream


def collect(args, host, nets, emit):
    import numpy as np

    from scripts.netv2_early_turn.pilot import (
        ACTIVE, HP_FRACTION, MON_NUM, chunks, opponent_orders, play, rng, root_scores, words,
    )

    layer = None
    if args.tactical_features:
        from porygon.v2.damage import DamageFeatures
        layer = DamageFeatures(9).to(args.device).eval()
    branches = []
    chosen_games = set()

    def screen_root(state, choices, _):
        game, turn = state["id"], state["turn"]
        if game in chosen_games:
            return
        legal, scores, obs = root_scores(host, nets[0], args, state, 0)
        own = np.asarray(obs["mon_num"]).reshape(12, len(MON_NUM))[:6]
        active = own[own[:, ACTIVE].argmax()]
        switch_slots = legal < 6
        switch = int(legal[switch_slots][scores[switch_slots].argmax()]) if switch_slots.any() else None
        screen = {"game": game, "turn": turn, "hp": float(active[HP_FRACTION]),
                  "stay": choices[0]["action"], "switch": switch}
        if not eligible(screen):
            emit({"kind": "screen", **screen})
            return
        chosen_games.add(game)
        if layer is not None:
            gap = scores[legal == switch][0] - scores[legal == screen["stay"]][0]
            screen["features"] = tactical_features(layer, host.fields, obs, args.device,
                                                   screen["stay"], switch, gap)
        foes = opponent_orders(host, nets[1], args, state)
        emit({"kind": "screen", **screen, "opponent": foes})
        for rep, foe in enumerate(foes):
            for arm, action in enumerate((screen["stay"], switch)):
                branch = {"id": f"{game}:{turn}:{rep}:{arm}", "root": state["root"],
                          "seed": words(args.seed, 2, game, turn, rep),
                          "choices": [{"side": 0, "action": action}, {"side": 1, "action": foe}]}
                if arm == 0:
                    branch["replacement"] = switch
                branches.append(branch)

    for games in chunks(list(range(args.games)), args.batch):
        originals = [{"id": i, "seed": words(args.seed, 0, i, 0),
                      "teamSeeds": [words(args.seed, 0, i, j) for j in (1, 2)]} for i in games]
        streams = {(i, side): rng(args.seed, 1, i, side) for i in games for side in (0, 1)}
        play(host, nets, args.device, host.call("new", batch=originals), streams, screen_root,
             lambda state: emit({"kind": "original", **state}))

    def unexpected_root(*_):
        raise ValueError("Continuation produced an original root")

    for batch in chunks(branches, args.batch):
        inputs = {b["id"]: b for b in batch}
        streams = {}
        coupling = request_stream(args.seed) if args.request_rng else None
        if coupling is None:
            for key in inputs:
                game, turn, rep, _ = map(int, key.split(":"))
                for side in (0, 1):
                    streams[key, side] = rng(args.seed, 3, game, turn, rep, side)

        def finish(state):
            branch = inputs[state["id"]]
            emit({"kind": "continuation", **state, "root_seed": branch["seed"],
                  "root_choices": branch["choices"], "replacement": branch.get("replacement")})

        play(host, nets, args.device, host.call("fork", batch=batch), streams, unexpected_root, finish,
             request_rng=coupling)
    emit({"kind": "end", "games": args.games, "continuations": len(branches)})


def audit(rows):
    config, *body, end = rows
    assert config["kind"] == "config" and end["kind"] == "end"
    assert end["games"] == config["games"] and config["hp_limit"] == HP_LIMIT
    chosen, originals, branches, screened = {}, {}, {}, {}
    for row in body:
        if row["kind"] == "screen":
            game, turn = row["game"], row["turn"]
            assert 0 <= game < config["games"] and turn in TURNS and 0 <= row["hp"] <= 1
            assert game not in chosen and turn > screened.get(game, 0)
            screened[game] = turn
            assert ("opponent" in row) == eligible(row)
            if eligible(row):
                assert len(row["opponent"]) == config["replicates"] and 0 <= row["switch"] < 6
                if config.get("tactical_features"):
                    assert set(row["features"]) == set(FEATURES)
                    assert all(math.isfinite(value) for value in row["features"].values())
                    assert math.isclose(row["features"]["active_hp"], row["hp"], abs_tol=1e-7)
                chosen[game] = row
        else:
            assert row["terminal"] and not row["truncated"] and row["winner"] in SCORE
            records = {"original": originals, "continuation": branches}[row["kind"]]
            assert row["id"] not in records
            records[row["id"]] = row
    assert set(originals) == set(range(config["games"]))
    assert len(branches) == end["continuations"]
    assert all(originals[game]["turn"] >= turn for game, turn in screened.items())

    effects = []
    status, root_traps, wins = Counter(), 0, Counter()
    for game, screen in chosen.items():
        turn, replacement = screen["turn"], screen["switch"]
        effects_at_root = []
        seeds = set()
        for rep, foe in enumerate(screen["opponent"]):
            seed = branches[f"{game}:{turn}:{rep}:0"]["root_seed"]
            assert len(seed) == 4 and all(type(word) is int and 0 <= word < 65536 for word in seed)
            assert tuple(seed) not in seeds
            seeds.add(tuple(seed))
            for arm, action in enumerate((screen["stay"], replacement)):
                row = branches.pop(f"{game}:{turn}:{rep}:{arm}")
                assert row["root_seed"] == seed
                assert row["root_choices"] == [{"side": 0, "action": action}, {"side": 1, "action": foe}]
                assert row["replacement"] == (None if arm else replacement)
                assert row["root_traps"] in ([], [0], [1], [0, 1])
                root_traps += bool(row["root_traps"])
                if arm == 0:
                    assert row["replacement_status"] in REPLACEMENT_STATUSES
                    status[row["replacement_status"]] += 1
                    stay_score = SCORE[row["winner"]]
                    wins["stay"] += stay_score
                else:
                    assert "replacement_status" not in row
                    switch_score = SCORE[row["winner"]]
                    wins["switch"] += switch_score
            effects_at_root.append(stay_score - switch_score)
        effects.append(sum(effects_at_root) / config["replicates"])
    assert not branches
    all_games = effects + [0] * (config["games"] - len(effects))
    return {"originals": len(all_games), "selected_roots": len(effects),
            "continuations": end["continuations"], "replacement": dict(status),
            "terminal_scores_on_changed_roots": dict(wins), "root_traps": root_traps,
            "stay_minus_switch": paired_interval(all_games),
            "selected_roots_only": paired_interval(effects) if len(effects) > 1 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--focal", type=Path)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--games", type=int)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tactical-features", action="store_true")
    parser.add_argument("--request-rng", action="store_true", help="Pair policy RNG by turn and request type")
    args = parser.parse_args()
    if args.audit:
        open_file = gzip.open if args.audit.suffix == ".gz" else open
        with open_file(args.audit, "rt") as stream:
            print(json.dumps(audit([json.loads(line) for line in stream]), indent=2))
        return
    if None in (args.focal, args.opponent, args.out, args.seed, args.games, args.replicates):
        parser.error("Collection requires both checkpoints, output, seed, games, and replicates")
    if args.seed < 0 or args.games < 2 or min(args.replicates, args.batch) < 1:
        parser.error("Use a nonnegative seed, at least two games, and positive batch and replicate counts")
    from porygon.v2.model import load
    from scripts.netv2_early_turn.pilot import HOST, Host

    paths = args.focal, args.opponent
    hashes = {}
    networks = {}
    for path in dict.fromkeys(paths):
        with path.open("rb") as f:
            hashes[path] = hashlib.file_digest(f, "sha256").hexdigest()
        networks[path] = load(path, args.device)
    nets = tuple(networks[path] for path in paths)
    flags = {bool(getattr(net, "own_tera_visible", False)) for net in nets}
    if len(flags) != 1 or any(net.gen != 9 for net in nets):
        parser.error("Two Gen 9 policies with matching observation specs are required")
    with args.out.open("x") as output:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=output, flush=True)

        emit({"kind": "config", "seed": args.seed, "games": args.games, "replicates": args.replicates,
              "hp_limit": HP_LIMIT, "sha256": [hashes[path] for path in paths],
              **({"tactical_features": True} if args.tactical_features else {}),
              **({"request_rng": True} if args.request_rng else {})})
        with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
            try:
                collect(args, Host(process, flags.pop()), nets, emit)
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if process.returncode:
            raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
