"""Run a fixed set of original gen9 games and paired early-turn continuations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import batch_to_tensors, load, model_keys

TURNS = (5, 10, 15)
DTYPES = {"f32": np.float32, "i16": np.int16, "u8": np.uint8}
HOST = Path(__file__).with_name("pilot_host.js")


def rng(seed, *key):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def words(seed, *key):
    return rng(seed, *key).integers(0, 65536, size=4).tolist()


def chunks(records, size):
    for i in range(0, len(records), size):
        yield records[i:i + size]


class Host:
    def __init__(self, proc, own_tera, lookahead=False):
        self.proc = proc
        self.fields = {name: (DTYPES[dtype], shape)
                       for name, dtype, shape in self.call("hello", ownTera=own_tera, searchProposals=lookahead)
                       if name in model_keys(9)}
        assert set(self.fields) == set(model_keys(9))

    def call(self, op, **args):
        self.proc.stdin.write(json.dumps({"op": op, **args}) + "\n")
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline()
        if not reply:
            raise RuntimeError(f"simulator host stopped during {op}")
        return json.loads(reply)


@torch.inference_mode()
def choose(net, fields, entries, pick_rng, device):
    arrays = {
        name: np.asarray([obs[name] for _, _, obs in entries], dtype=dtype).reshape(len(entries), *shape)
        for name, (dtype, shape) in fields.items()
    }
    inputs = batch_to_tensors(arrays, device)
    logits = net(inputs, aux=False)["logits"].cpu().numpy()
    choices = []
    for (game_id, side, _), row, mask in zip(entries, logits, arrays["action_mask"], strict=True):
        legal = np.flatnonzero(mask)
        scores = row[legal].astype(np.float64) / 0.5
        if not len(legal) or not np.isfinite(scores).all():
            raise RuntimeError(f"invalid legal logits in {game_id}, side {side}")
        weights = np.exp(scores - scores.max())
        i = pick_rng[game_id, side].choice(len(legal), p=weights / weights.sum())
        alternate = None
        if len(legal) > 1:
            scores[i] = -np.inf
            alternate = int(legal[scores.argmax()])
        choices.append((game_id, {"side": side, "action": int(legal[i])}, alternate))
    return choices


def play(host, nets, device, initial, pick_rng, on_root, finish):
    states = initial
    rejects = {state["id"]: 0 for state in states}
    root_traps = {state["id"]: state.get("root_traps", []) for state in states}
    while states:
        active = {}
        for state in states:
            game_id = state["id"]
            rejects[game_id] += len(state.get("rejected", []))
            if "decisions" not in state:
                finish({**state, "rejections": rejects[game_id], "root_traps": root_traps[game_id]})
            else:
                active[game_id] = state
        actions = {game_id: [] for game_id in active}
        alternatives = {}
        # Each call sees a single player's first-person observations, with no simulator roots.
        for side, net in enumerate(nets):
            entries = [(game_id, side, decision["obs"])
                       for game_id, state in active.items() for decision in state["decisions"]
                       if decision["side"] == side]
            if entries:
                for game_id, action, alternate in choose(net, host.fields, entries, pick_rng, device):
                    actions[game_id].append(action)
                    if side == 0:
                        alternatives[game_id] = alternate
        for game_id, state in active.items():
            if state["root"] is not None:
                on_root(state, actions[game_id], alternatives[game_id])
        states = host.call("step", batch=[{"id": game_id, "choices": choices}
                                         for game_id, choices in actions.items()]) if active else []


def run(args, host, nets, emit, proposal=None):
    branches = []
    failures = 0
    turns = (5,) if proposal is not None else TURNS

    def finish(kind, state):
        nonlocal failures
        failures += int(not state.get("terminal"))
        emit({"kind": kind, **state})

    for games in chunks(list(range(args.games)), args.batch):
        originals = [{"id": i, "seed": words(args.seed, 0, i, 0),
                      "teamSeeds": [words(args.seed, 0, i, j) for j in (1, 2)]} for i in games]
        pick_rng = {(i, side): rng(args.seed, 1, i, side) for i in games for side in (0, 1)}
        found = {i: set() for i in games}

        def on_root(state, choices, alternate):
            root, turn = state["root"], state["turn"]
            game_id = int(root.split(":")[0])
            found[game_id].add(turn)
            record = {"kind": "root", "game": game_id, "turn": turn}
            if proposal is not None:
                seed = int(rng(args.seed, 4, game_id, turn).integers(2**32))
                raw, search, fallback = proposal(state["search"], f"pilot-{root}", seed)
                choices = [{"side": 0, "action": raw}, choices[1]]
                alternate = None if raw == search else search
                record.update(fallback=fallback, proposal_seed=seed)
            emit({**record, "choices": choices, "alternate": alternate})
            if alternate is None:
                return
            for replicate in range(args.replicates):
                seed = words(args.seed, 2, game_id, turn, replicate)
                for arm, candidate in enumerate((choices[0]["action"], alternate)):
                    branch_id = f"{root}:{replicate}:{arm}"
                    branches.append({"id": branch_id, "root": root, "seed": seed,
                                     "choices": [{"side": 0, "action": candidate}, choices[1]]})

        def finish_original(state):
            missing = sorted(set(turns) - found[state["id"]])
            finish("original", {**state, "missing_turns": missing})

        play(host, nets, args.device, host.call("new", batch=originals), pick_rng, on_root, finish_original)

    def unexpected_root(*_):
        raise RuntimeError("continuation generated a new root")

    for batch in chunks(branches, args.batch):
        pick_rng = {}
        for branch in batch:
            key = tuple(map(int, branch["id"].split(":")))
            if proposal is not None:
                key = key[:-1]  # the two arms start from the same policy RNG streams
            for side in (0, 1):
                pick_rng[branch["id"], side] = rng(args.seed, 3, *key, side)
        play(host, nets, args.device, host.call("fork", batch=batch), pick_rng,
             unexpected_root, lambda state: finish("continuation", state))
    emit({"kind": "end", "games": args.games, "branches": len(branches), "failures": failures})
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focal", type=Path, required=True)
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lookahead", action="store_true", help="compare the live gate and raw draw at turn five")
    parser.add_argument("--leaf-device", default="cpu", help="device for Lookahead2 leaf scoring")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or min(args.games, args.replicates, args.batch) < 1:
        parser.error("seed must be nonnegative and counts positive")
    paths = (args.focal.resolve(), args.opponent.resolve())
    net_by_path = {path: load(path, args.device) for path in dict.fromkeys(paths)}
    nets = tuple(net_by_path[path] for path in paths)
    flags = {bool(getattr(net, "own_tera_visible", False)) for net in nets}
    if any(net.gen != 9 for net in nets) or len(flags) != 1:
        parser.error("two gen9 policies with matching observation specs are required")
    hashes = []
    for path in paths:
        with path.open("rb") as f:
            hashes.append(hashlib.file_digest(f, "sha256").hexdigest())

    with args.out.open("x") as output, ExitStack() as resources:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=output, flush=True)

        proposal = None
        mode = {}
        if args.lookahead:
            from scripts.netv2_early_turn.search_proposal import proposal_runner
            proposal = resources.enter_context(proposal_runner(paths[0], args.leaf_device))
            mode = {"proposal": "lookahead2", "leaf_device": args.leaf_device}
        emit({"kind": "config", "models": list(map(str, paths)), "sha256": hashes,
              "seed": args.seed, "temperature": 0.5, "device": args.device, "batch": args.batch,
              "games": args.games, "replicates": args.replicates, "turns": (5,) if args.lookahead else TURNS, **mode})
        with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                host = Host(proc, flags.pop(), args.lookahead)
                failures = run(args, host, nets, emit, proposal)
            except Exception as exc:
                emit({"kind": "error", "error": str(exc)})
                raise
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if proc.returncode:
            emit({"kind": "error", "host_exit": proc.returncode})
            raise SystemExit(proc.returncode)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
