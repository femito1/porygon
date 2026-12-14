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
from porygon.v2.spec import MON_NUM, v21_view

TURNS = (5, 10, 15)
DTYPES = {"f32": np.float32, "i16": np.int16, "u8": np.uint8}
HOST = Path(__file__).with_name("pilot_host.js")
ACTIVE = MON_NUM.index("active")
HP_FRACTION = MON_NUM.index("hp_frac")


def rng(seed, *key):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def words(seed, *key):
    return rng(seed, *key).integers(0, 65536, size=4).tolist()


def chunks(records, size):
    for i in range(0, len(records), size):
        yield records[i:i + size]


class Host:
    def __init__(self, proc, own_tera, lookahead=False, turn5_only=False, opening_modal=False,
                 forced_switch=False, early_joint=False, capture_roots=True):
        self.proc = proc
        self.own_tera = own_tera
        self.fields = {name: (DTYPES[dtype], shape)
                       for name, dtype, shape in self.call("hello", ownTera=own_tera,
                                                          searchProposals=lookahead, turn5Only=turn5_only,
                                                          openingModal=opening_modal, forcedSwitch=forced_switch,
                                                          earlyJoint=early_joint, captureRoots=capture_roots)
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
def masked_scores(net, fields, entries, device, *, own_tera=False):
    arrays = {
        name: np.asarray([obs[name] for _, _, obs in entries], dtype=dtype).reshape(len(entries), *shape)
        for name, (dtype, shape) in fields.items()
    }
    if own_tera and not getattr(net, "own_tera_visible", False):
        arrays = v21_view(arrays)
    inputs = batch_to_tensors(arrays, device)
    logits = net(inputs, aux=False)["logits"].cpu().numpy()
    for (game_id, side, _), row, mask in zip(entries, logits, arrays["action_mask"], strict=True):
        legal = np.flatnonzero(mask)
        scores = row[legal].astype(np.float64) / 0.5
        if not len(legal) or not np.isfinite(scores).all():
            raise RuntimeError(f"invalid legal logits in {game_id}, side {side}")
        yield game_id, side, legal, scores


def choose(net, fields, entries, pick_rng, device, *, own_tera=False):
    choices = []
    for game_id, side, legal, scores in masked_scores(net, fields, entries, device, own_tera=own_tera):
        weights = np.exp(scores - scores.max())
        i = pick_rng[game_id, side].choice(len(legal), p=weights / weights.sum())
        alternate = None
        if len(legal) > 1:
            scores[i] = -np.inf
            alternate = int(legal[scores.argmax()])
        choices.append((game_id, {"side": side, "action": int(legal[i])}, alternate))
    return choices


def shortlist(raw, legal, scores):
    candidates = [raw]
    for start, end in ((6, 10), (0, 6), (22, 26)):  # move, switch, Tera move
        family = np.flatnonzero((legal >= start) & (legal < end) & (legal != raw))
        if len(family):
            candidates.append(int(legal[family[scores[family].argmax()]]))
    return candidates


def action_features(obs, candidates, legal, scores):
    mons = np.asarray(obs["mon_num"]).reshape(12, len(MON_NUM))
    own = int(np.argmax(mons[:6, ACTIVE]))
    foe = 6 + int(np.argmax(mons[6:, ACTIVE]))
    own_hp, foe_hp = mons[[own, foe], HP_FRACTION]
    boosts = np.asarray(obs["boosts"]).reshape(12, 7)
    odds = dict(zip(legal.tolist(), np.clip(scores - scores.max(), -12, 0).tolist(), strict=True))
    features = []
    for action in candidates:
        switch, tera = action < 6, action >= 22
        actor = action if switch else own
        features.append([
            odds[action], int(switch), int(tera),
            int(switch) * own_hp, int(switch) * mons[actor, HP_FRACTION],
            int(tera) * own_hp, int(tera) * foe_hp,
            int(switch) * boosts[foe, :5].max() / 6,
            int(tera) * boosts[own, :5].max() / 6,
        ])
    return features


def sample_actions(args, state, legal, weights, stream):
    return [int(rng(args.seed, stream, state["id"], state["turn"], rep).choice(legal, p=weights / weights.sum()))
            for rep in range(args.replicates)]


def root_scores(host, net, args, state, side):
    obs = next(d["obs"] for d in state["decisions"] if d["side"] == side)
    _, _, legal, scores = next(masked_scores(net, host.fields, [(state["id"], side, obs)], args.device,
                                             own_tera=host.own_tera))
    return legal, scores, obs


def opponent_orders(host, net, args, state):
    legal, scores, _ = root_scores(host, net, args, state, 1)
    return sample_actions(args, state, legal, np.exp(scores - scores.max()), 5)


def headroom_root(host, nets, args, state, raw):
    legal, scores, obs = root_scores(host, nets[0], args, state, 0)
    game_id = state["id"]
    candidates = shortlist(raw, legal, scores)
    features = {}
    if args.opening_modal:
        candidate = candidates[1] if len(candidates) > 1 and 6 <= candidates[1] < 10 else None
        forecast = {"reason": "move_menu"}
        if 6 <= raw < 10 and candidate is not None:
            seeds = [words(args.seed, 6, game_id, i) for i in range(9)]
            forecast = host.call("opening-modal", gameId=game_id, actions=[raw, candidate], seeds=seeds)
        features.update(forecast=forecast)
        candidates = [raw, candidate] if forecast["reason"] == "override" else [raw]
    if args.ranker_features:
        features = {"ranker_features": action_features(obs, candidates, legal, scores)}
    return candidates, opponent_orders(host, nets[1], args, state), features


def play(host, nets, device, initial, pick_rng, on_root, finish, *, request_rng=None, observe=None,
         lock_tera=()):
    states = initial
    rejects = {state["id"]: 0 for state in states}
    restricted = dict.fromkeys(lock_tera, 0)
    root_traps = {state["id"]: state.get("root_traps", []) for state in states}
    while states:
        active = {}
        for state in states:
            game_id = state["id"]
            if observe is not None:
                observe(state)
            rejects[game_id] += len(state.get("rejected", []))
            if "decisions" not in state:
                metadata = {"restricted_tera_requests": restricted[game_id]} if game_id in restricted else {}
                finish({**state, **metadata, "rejections": rejects[game_id], "root_traps": root_traps[game_id]})
            else:
                active[game_id] = state
        actions = {game_id: [] for game_id in active}
        alternatives = {}
        # Each call sees a single player's first-person observations, with no simulator roots.
        for side, net in enumerate(nets):
            entries = [(game_id, side, decision["obs"])
                       for game_id, state in active.items() for decision in state["decisions"]
                       if decision["side"] == side]
            if side == 0 and lock_tera:
                for index, (game_id, _, obs) in enumerate(entries):
                    if game_id in restricted and any(obs["action_mask"][22:26]):
                        mask = obs["action_mask"][:22] + [0] * 4
                        if not any(mask):
                            raise ValueError("Tera lock removed every legal focal action")
                        entries[index] = (game_id, side, {**obs, "action_mask": mask})
                        restricted[game_id] += 1
            if entries:
                streams = pick_rng if request_rng is None else {
                    (game_id, side): request_rng(game_id, side, active[game_id]["turn"], obs)
                    for game_id, _, obs in entries
                }
                for game_id, action, alternate in choose(
                        net, host.fields, entries, streams, device, own_tera=host.own_tera):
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
    paired = proposal is not None or args.headroom or args.opening_modal
    turns = (1,) if args.opening_modal else (5,) if paired else TURNS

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
            if args.mixed_lookahead:
                seed = int(rng(args.seed, 4, game_id, turn).integers(2**32))
                raw, incumbent, fallback, support = proposal(state["search"], f"pilot-{root}", seed)
                mixed = sample_actions(args, state, list(support), np.asarray(list(support.values())), 7)
                opposing = opponent_orders(host, nets[1], args, state)
                emit({**record, "choices": [{"side": 0, "action": incumbent}, choices[1]], "alternate": None,
                      "raw": raw, "fallback": fallback, "proposal_seed": seed, "support": support,
                      "mixed_actions": mixed, "opponent_actions": opposing})
                for rep, (action, foe) in enumerate(zip(mixed, opposing, strict=True)):
                    if action == incumbent:
                        continue
                    for arm, candidate in enumerate((incumbent, action)):
                        branches.append({"id": f"{root}:{rep}:{arm}", "root": root,
                                         "seed": words(args.seed, 2, game_id, turn, rep),
                                         "choices": [{"side": 0, "action": candidate},
                                                     {"side": 1, "action": foe}]})
                return
            if proposal is not None:
                seed = int(rng(args.seed, 4, game_id, turn).integers(2**32))
                raw, search, fallback = proposal(state["search"], f"pilot-{root}", seed)
                choices = [{"side": 0, "action": raw}, choices[1]]
                alternate = None if raw == search else search
                record.update(fallback=fallback, proposal_seed=seed)
            candidates = [choices[0]["action"]] if alternate is None else [choices[0]["action"], alternate]
            opponent_actions = [choices[1]["action"]] * args.replicates
            if args.headroom or args.opening_modal:
                candidates, opponent_actions, features = headroom_root(host, nets, args, state, choices[0]["action"])
                record.update(candidates=candidates, opponent_actions=opponent_actions, **features)
            emit({**record, "choices": choices, "alternate": None if args.headroom or args.opening_modal else alternate})
            if len(candidates) == 1:
                return
            for replicate in range(args.replicates):
                seed = words(args.seed, 2, game_id, turn, replicate)
                for arm, candidate in enumerate(candidates):
                    branch_id = f"{root}:{replicate}:{arm}"
                    branches.append({"id": branch_id, "root": root, "seed": seed,
                                     "choices": [{"side": 0, "action": candidate},
                                                 {"side": 1, "action": opponent_actions[replicate]}]})

        def finish_original(state):
            missing = sorted(set(turns) - found[state["id"]])
            finish("original", {**state, "missing_turns": missing})

        play(host, nets, args.device, host.call("new", batch=originals), pick_rng, on_root, finish_original)

    def unexpected_root(*_):
        raise RuntimeError("continuation generated a new root")

    for batch in chunks(branches, args.batch):
        pick_rng = {}
        inputs = {branch["id"]: branch for branch in batch}
        for branch in batch:
            key = tuple(map(int, branch["id"].split(":")))
            if paired:
                key = key[:-1]  # each candidate starts from the same policy RNG streams
            for side in (0, 1):
                pick_rng[branch["id"], side] = rng(args.seed, 3, *key, side)

        def finish_continuation(state):
            if args.headroom or args.opening_modal or args.mixed_lookahead:
                order = inputs[state["id"]]
                state.update(root_seed=order["seed"], root_choices=order["choices"])
            finish("continuation", state)

        play(host, nets, args.device, host.call("fork", batch=batch), pick_rng,
             unexpected_root, finish_continuation)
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--lookahead", action="store_true", help="compare the live gate and raw draw at turn five")
    modes.add_argument("--mixed-lookahead", action="store_true", help="compare mixed and pure gated search at turn five")
    modes.add_argument("--headroom", action="store_true", help="compare action families using split-seed continuations")
    modes.add_argument("--opening-modal", action="store_true", help="test the modal forecast's turn-one attack change")
    parser.add_argument("--ranker-features", action="store_true", help="save focal turn-five features with headroom labels")
    parser.add_argument("--leaf-device", default="cpu", help="device for Lookahead2 leaf scoring")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or min(args.games, args.replicates, args.batch) < 1:
        parser.error("seed must be nonnegative and counts positive")
    if args.headroom and args.replicates % 2:
        parser.error("headroom requires an even number of replicates")
    if args.ranker_features and not args.headroom:
        parser.error("--ranker-features requires --headroom")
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
        mode = {"proposal": "headroom"} if args.headroom else {}
        if args.opening_modal:
            mode = {"proposal": "opening-modal"}
        if args.ranker_features:
            mode["ranker_features"] = 1
        if args.lookahead or args.mixed_lookahead:
            from scripts.netv2_early_turn.search_proposal import proposal_runner
            proposal = resources.enter_context(proposal_runner(paths[0], args.leaf_device, args.mixed_lookahead))
            mode = {"proposal": "mixed-lookahead" if args.mixed_lookahead else "lookahead2",
                    "leaf_device": args.leaf_device}
        emit({"kind": "config", "models": list(map(str, paths)), "sha256": hashes,
              "seed": args.seed, "temperature": 0.5, "device": args.device, "batch": args.batch,
              "games": args.games, "replicates": args.replicates,
              "turns": (1,) if args.opening_modal else (5,) if proposal or args.headroom else TURNS, **mode})
        with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                host = Host(proc, flags.pop(), proposal is not None, args.headroom, args.opening_modal)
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
