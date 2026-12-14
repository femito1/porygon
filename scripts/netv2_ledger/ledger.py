"""Luck ledger: split the one-turn change of the critic's win probability into my move, their move, dice and the rest.

Games are self-play at the training temperature (1). Joint decisions are saved uniformly at random. Each root is
forked into A own actions x B opposing actions x K dice seeds, all actions drawn from the policy. Each fork runs
until side one's next decision (the state PPO bootstraps from) or the end, and its value is recorded.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import batch_to_tensors, load, model_keys
from porygon.v2.spec import v21_view

DTYPES = {"f32": np.float32, "i16": np.int16, "u8": np.uint8}


def rng(seed, *key):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def words(seed, *key):
    return rng(seed, *key).integers(0, 65536, size=4).tolist()


class Host:
    def __init__(self, proc, own_tera):
        self.proc, self.own_tera = proc, own_tera
        self.fields = {n: (DTYPES[d], s) for n, d, s in self.call("hello", ownTera=own_tera) if n in model_keys(9)}
        assert set(self.fields) == set(model_keys(9))

    def call(self, op, **args):
        self.proc.stdin.write(json.dumps({"op": op, **args}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"simulator host stopped during {op}")
        return json.loads(line)


@torch.inference_mode()
def evaluate(net, host, observations, device):
    """Policy over legal actions at temperature 1 and win probability, for each first-person observation."""
    arrays = {n: np.asarray([o[n] for o in observations], dtype=d).reshape(len(observations), *s)
              for n, (d, s) in host.fields.items()}
    if host.own_tera and not getattr(net, "own_tera_visible", False):
        arrays = v21_view(arrays)
    out = net(batch_to_tensors(arrays, device), aux=False)
    logits = out["logits"].float().cpu().numpy().astype(np.float64)
    values = out["value"].float().cpu().numpy().astype(np.float64).reshape(-1)
    result = []
    for row, mask, value in zip(logits, arrays["action_mask"], values, strict=True):
        legal = np.flatnonzero(mask)
        w = np.exp(row[legal] - row[legal].max())
        result.append((legal, w / w.sum(), (float(value) + 1) / 2))  # the head outputs 2p - 1
    return result


def advance(net, host, states, device, draw, stop):
    """Evaluate all pending decisions once. Returns (choices by id, side-one evaluation by id)."""
    flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
    scored = evaluate(net, host, [o for *_, o in flat], device)
    own, choices = {}, {}
    for (i, side, _), ev in zip(flat, scored, strict=True):
        if side == 0:
            own[i] = ev
        choices.setdefault(i, []).append((side, ev))
    moves = {}
    for i, evs in choices.items():
        if stop(i, own):
            continue
        moves[i] = [{"side": side, "action": int(draw(i).choice(legal, p=p))} for side, (legal, p, _) in evs]
    return moves, own, choices


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--root-prob", type=float, default=0.08)
    ap.add_argument("--own", type=int, default=4)
    ap.add_argument("--foe", type=int, default=4)
    ap.add_argument("--dice", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net = load(a.net, a.device)
    own_tera = bool(getattr(net, "own_tera_visible", False))
    errors = 0
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)
        host = Host(proc, own_tera)
        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}})
        for start in range(0, a.games, a.batch):
            ids = range(start, min(a.games, start + a.batch))
            states = host.call("new", batch=[{"id": f"g{g}", "seed": words(a.seed, 0, g, 0),
                                              "teamSeeds": [words(a.seed, 0, g, 1), words(a.seed, 0, g, 2)]}
                                             for g in ids])
            play_rng = {f"g{g}": rng(a.seed, 1, g) for g in ids}
            root_rng = {f"g{g}": rng(a.seed, 2, g) for g in ids}
            roots = []
            while states:
                for s in states:
                    if "error" in s:
                        errors += 1
                        emit({"kind": "error", **s})
                    elif "terminal" in s:
                        emit({"kind": "game", **s})
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                moves, own, evs = advance(net, host, states, a.device, lambda i: play_rng[i], lambda i, o: False)
                saves = []
                for s in states:
                    if s["joint"] and root_rng[s["id"]].random() < a.root_prob:
                        name = f"{s['id']}r{len(roots)}"
                        saves.append({"id": s["id"], "root": name})
                        roots.append((name, s["turn"], dict(evs[s["id"]])))
                if saves:
                    host.call("save", batch=saves)
                states = host.call("step", batch=[{"id": i, "choices": c} for i, c in moves.items()])
            for name, turn, ev in roots:
                key = [int(x) for x in name[1:].split("r")]
                draw = rng(a.seed, 3, *key)
                mine = [int(x) for x in draw.choice(ev[0][0], p=ev[0][1], size=a.own)]
                foes = [int(x) for x in draw.choice(ev[1][0], p=ev[1][1], size=a.foe)]
                forks = [(i, j, k) for i in range(a.own) for j in range(a.foe) for k in range(a.dice)]
                children = host.call("fork", batch=[
                    {"id": f"{i}:{j}:{k}", "root": name, "seed": words(a.seed, 4, *key, i, j, k),
                     "choices": [{"side": 0, "action": mine[i]}, {"side": 1, "action": foes[j]}]}
                    for i, j, k in forks])
                fork_rng = {f"{i}:{j}:{k}": rng(a.seed, 5, *key, i, j, k) for i, j, k in forks}
                value, ended = {}, 0
                while children:
                    live = []
                    for c in children:
                        if "error" in c:
                            errors += 1
                            emit({"kind": "error", "root": name, **c})
                        elif "terminal" in c:
                            ended += 1
                            value[c["id"]] = {"p1": 1.0, "p2": 0.0}.get(c["winner"], 0.5)
                        else:
                            live.append(c)
                    if not live:
                        break
                    moves, own, _ = advance(net, host, live, a.device, lambda i: fork_rng[i], lambda i, o: i in o)
                    value.update({i: ev_[2] for i, ev_ in own.items()})
                    if own:
                        host.call("drop", batch=[{"id": i} for i in own])
                    children = host.call("step", batch=[{"id": i, "choices": c} for i, c in moves.items()]) if moves else []
                emit({"kind": "root", "root": name, "turn": turn, "value": ev[0][2], "foe_value": ev[1][2],
                      "pi": ev[0][1].round(5).tolist(), "legal": ev[0][0].tolist(), "mine": mine, "foes": foes,
                      "ended": ended, "child": [value.get(f"{i}:{j}:{k}") for i, j, k in forks]})
            host.call("clear")
        emit({"kind": "end", "errors": errors})
        proc.stdin.close()
    raise SystemExit(bool(proc.returncode))


if __name__ == "__main__":
    main()
