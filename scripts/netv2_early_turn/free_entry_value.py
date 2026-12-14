"""Compare forced-switch and post-entry win values against disjoint terminal draws."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from porygon.v2.model import batch_to_tensors, load
from porygon.v2.spec import FIELD_NUM

from scripts.netv2_early_turn.early_ko import paired_interval
from scripts.netv2_early_turn.free_entry import SCORE
from scripts.netv2_early_turn.pilot import (
    HOST, Host, chunks, play, rng, root_scores, sample_actions, words,
)


FORCED = FIELD_NUM.index("force_switch")


@torch.inference_mode()
def value(net, fields, obs, device):
    arrays = {key: np.asarray(obs[key], dtype=dtype).reshape(1, *shape)
              for key, (dtype, shape) in fields.items()}
    return float(net(batch_to_tensors(arrays, device), aux=False)["win_logit"].sigmoid().item())


def collect(args, host, nets, emit):
    branches = []

    def on_root(state, _, __):
        game, turn = state["id"], state["turn"]
        legal, scores, obs = root_scores(host, nets[0], args, state, 0)
        assert all(0 <= a < 6 for a in legal) and obs["field_num"][FORCED] == 1
        orders = sample_actions(args, state, legal, np.exp(scores - scores.max()), 5)
        emit({"kind": "root", "game": game, "turn": turn, "orders": orders,
              "before": value(nets[0], host.fields, obs, args.device)})
        for rep, action in enumerate(orders):
            branches.append({"id": f"{game}:{turn}:{rep}", "root": state["root"],
                             "seed": words(args.seed, 2, game, turn, rep),
                             "choices": [{"side": 0, "action": action}]})

    for games in chunks(list(range(args.games)), args.batch):
        originals = [{"id": i, "seed": words(args.seed, 0, i, 0),
                      "teamSeeds": [words(args.seed, 0, i, j) for j in (1, 2)]} for i in games]
        policy_rng = {(i, side): rng(args.seed, 1, i, side) for i in games for side in (0, 1)}
        play(host, nets, args.device, host.call("new", batch=originals), policy_rng, on_root,
             lambda state: emit({"kind": "original", **state}))

    def unexpected_root(*_):
        raise ValueError("Continuation produced a new root")

    for batch in chunks(branches, args.batch):
        inputs = {row["id"]: row for row in batch}
        predictions = {}
        policy_rng = {(key, side): rng(args.seed, 3, *map(int, key.split(":")), side)
                      for key in inputs for side in (0, 1)}

        def observe(state):
            key = state["id"]
            if key in predictions:
                return
            for request in state.get("decisions", []):
                if request["side"] == 0 and not request["obs"]["field_num"][FORCED]:
                    predictions[key] = value(nets[0], host.fields, request["obs"], args.device)

        def finish(state):
            key = state["id"]
            after = predictions.get(key)
            if after is None:
                after = SCORE[state["winner"]]
            emit({"kind": "continuation", **state, "after": after,
                  "terminal_before_regular_request": key not in predictions,
                  "seed": inputs[key]["seed"], "choice": inputs[key]["choices"][0]["action"]})

        play(host, nets, args.device, host.call("fork", batch=batch), policy_rng, unexpected_root, finish,
             observe=observe)
    emit({"kind": "end", "games": args.games, "continuations": len(branches)})


def audit(rows):
    config, *body, end = rows
    count, reps = config["games"], config["replicates"]
    assert config["kind"] == "config" and end["kind"] == "end" and end["games"] == count
    assert reps >= 2 and reps % 2 == 0
    roots, originals, branches = {}, {}, {}
    for row in body:
        if row["kind"] == "root":
            game = row["game"]
            assert game not in roots and len(row["orders"]) == reps and 0 <= row["before"] <= 1
            roots[game] = row
        else:
            records = {"original": originals, "continuation": branches}[row["kind"]]
            assert row["id"] not in records and row["terminal"] and not row["truncated"] and row["winner"] in SCORE
            records[row["id"]] = row
    assert set(originals) == set(range(count)) and len(branches) == end["continuations"] == len(roots) * reps
    before, after, differences = [], [], []
    terminal_first = 0
    split = reps // 2
    for game, root in roots.items():
        turn = root["turn"]
        assert 1 <= turn <= 15 and originals[game]["turn"] >= turn
        observed, predictions = [], []
        for rep, replacement in enumerate(root["orders"]):
            branch = branches.pop(f"{game}:{turn}:{rep}")
            assert 0 <= replacement < 6 and branch["choice"] == replacement
            assert branch["seed"] == words(config["seed"], 2, game, turn, rep)
            assert 0 <= branch["after"] <= 1 and not branch["root_traps"]
            observed.append(SCORE[branch["winner"]])
            predictions.append(branch["after"])
            terminal_first += branch["terminal_before_regular_request"]
        y = np.asarray(observed)
        a, b = np.asarray(predictions).reshape(2, split).mean(axis=1)
        before.append(float(np.mean((root["before"] - y)**2)))
        after.append(float(np.mean((np.repeat([b, a], split) - y)**2)))
        differences.append(before[-1] - after[-1])
    assert not branches and len(roots) > 1
    result = paired_interval(differences)
    decision = "ADVANCE" if result["estimate"] >= 0.002 and result["ci95"][0] > 0 else "UNRESOLVED"
    return {"decision": decision, "originals": count, "roots": len(roots),
            "continuations": end["continuations"], "terminal_before_regular_request": terminal_first,
            "forced_request_brier": float(np.mean(before)), "post_entry_brier": float(np.mean(after)),
            "brier_improvement": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--focal", type=Path)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--games", type=int)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.audit:
        opener = gzip.open if args.audit.suffix == ".gz" else open
        with opener(args.audit, "rt") as stream:
            print(json.dumps(audit([json.loads(line) for line in stream]), indent=2))
        return
    if None in (args.focal, args.opponent, args.out, args.seed, args.games):
        parser.error("Collection requires both checkpoints, output, seed, and games")
    if args.seed < 0 or args.games < 2 or args.batch < 1 or args.replicates < 2 or args.replicates % 2:
        parser.error("Use nonnegative seed, at least two games, positive batch, and an even draw count")
    hashes = []
    for path in (args.focal, args.opponent):
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    nets = tuple(load(path, args.device) for path in (args.focal, args.opponent))
    flags = {bool(getattr(net, "own_tera_visible", False)) for net in nets}
    if len(flags) != 1 or any(net.gen != 9 for net in nets):
        parser.error("Two Gen 9 policies with matching observation specs are required")
    with args.out.open("x") as output:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
        emit({"kind": "config", "games": args.games, "replicates": args.replicates,
              "seed": args.seed, "sha256": hashes})
        with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
            try:
                collect(args, Host(process, flags.pop(), forced_switch=True), nets, emit)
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
