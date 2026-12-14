"""How much of a battle's final result is luck that parallel universes can subtract?

From each root, play R battles to the end. At every joint decision, fork K parallel universes: same state, fresh moves
from both policies, fresh dice. Run them to the next joint decision and record both seats' critics there. The turn's luck
is the real next value minus the universes' mean. Its expectation is zero whatever the critic says, so
result - sum(luck) estimates the same win rate as the result, with less noise when the critic is informative.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from porygon.v2.model import load
from scripts.netv2_ledger.ledger import Host, evaluate, rng, words

WIN = {"p1": 1.0, "p2": 0.0}


def score(net, host, states, device):
    """{id: {side: (legal, probabilities, value)}} for every pending decision."""
    flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
    out = {}
    if flat:
        for (i, side, _), ev in zip(flat, evaluate(net, host, [o for *_, o in flat], device), strict=True):
            out.setdefault(i, {})[side] = ev
    return out


def draw(evs, gen):
    return [{"side": side, "action": int(gen.choice(evs[side][0], p=evs[side][1]))} for side in sorted(evs)]


def settle(net, host, states, gens, device, fail):
    """Run battles to their next joint decision or end: {id: ("end", result) | ("joint", turn, evaluations)}."""
    done = {}
    while states:
        live = []
        for s in states:
            if "error" in s:
                fail(s)
            elif "terminal" in s:
                done[s["id"]] = ("end", WIN.get(s["winner"], 0.5) if s["terminal"] else None)
            else:
                live.append(s)
        evs = score(net, host, live, device)
        moves = []
        for s in live:
            if s["joint"]:
                done[s["id"]] = ("joint", s["turn"], evs[s["id"]])
            else:
                moves.append({"id": s["id"], "choices": draw(evs[s["id"]], gens[s["id"]])})
        states = host.call("step", batch=moves) if moves else []
    return done


def pair(state):
    """Win probability for seat one, from seat one's critic and from seat two's."""
    return [state[1]] * 2 if state[0] == "end" else [state[2][0][2], 1 - state[2][1][2]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--roots", type=int, required=True)
    ap.add_argument("--playouts", type=int, default=8)
    ap.add_argument("--universes", type=int, default=8)
    ap.add_argument("--start-turns", type=int, nargs="+", default=[1, 5, 10, 15])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net = load(a.net, a.device)
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        errors = 0

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        def fail(s):
            nonlocal errors
            errors += 1
            emit({"kind": "error", **s})

        host = Host(proc, bool(getattr(net, "own_tera_visible", False)))
        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}})
        for r in range(a.roots):
            want = a.start_turns[r % len(a.start_turns)]
            gens = {"o": rng(a.seed, 0, r, 9)}
            state = settle(net, host, host.call("new", batch=[{"id": "o", "seed": words(a.seed, 0, r, 0),
                           "teamSeeds": [words(a.seed, 0, r, 1), words(a.seed, 0, r, 2)]}]), gens, a.device, fail).get("o")
            while state and state[0] == "joint" and state[1] < want:
                state = settle(net, host, host.call("step", batch=[{"id": "o", "choices": draw(state[2], gens["o"])}]),
                               gens, a.device, fail).get("o")
            if not state or state[0] == "end":
                emit({"kind": "skipped", "root": r, "want": want})
                continue
            host.call("save", batch=[{"id": "o", "root": "o"}])
            host.call("drop", batch=[{"id": "o"}])
            start, games = state, {}
            ids = [f"p{p}" for p in range(a.playouts)]
            gens = {i: rng(a.seed, 1, r, p) for p, i in enumerate(ids)}
            # the first turn of every playout starts from the saved root, with its own dice
            at = dict.fromkeys(ids, start)
            snapshot = dict.fromkeys(ids, "o")
            games = {i: {"luck": [], "turns": 0} for i in ids}
            step = 0
            while at:
                batch, kid_gen = [], {}
                for i, s in at.items():
                    for k in range(a.universes):
                        kid = f"{i}u{k}"
                        kid_gen[kid] = rng(a.seed, 2, r, int(i[1:]), step, k)
                        batch.append({"id": kid, "root": snapshot[i], "seed": words(a.seed, 3, r, int(i[1:]), step, k),
                                      "choices": draw(s[2], kid_gen[kid])})
                kids = settle(net, host, host.call("fork", batch=batch), kid_gen, a.device, fail)
                live = [k for k, s in kids.items() if s[0] == "joint"]
                if live:
                    host.call("drop", batch=[{"id": k} for k in live])
                moves = [{"id": i, "choices": draw(s[2], gens[i])} for i, s in at.items()]
                if step == 0:
                    nxt = host.call("fork", batch=[{**m, "root": "o", "seed": words(a.seed, 4, r, int(m["id"][1:]))} for m in moves])
                else:
                    nxt = host.call("step", batch=moves)
                    host.call("forget", batch=[{"id": i, "root": i} for i in at])
                settled = settle(net, host, nxt, gens, a.device, fail)
                following = {}
                for i in at:
                    s = settled.get(i)
                    u = [pair(kids[f"{i}u{k}"]) for k in range(a.universes)
                         if f"{i}u{k}" in kids and kids[f"{i}u{k}"][1] is not None]
                    if s is None or s[1] is None or len(u) < a.universes:
                        games[i]["broken"] = True
                        if s and s[0] == "joint":
                            host.call("drop", batch=[{"id": i}])
                        continue
                    games[i]["luck"].append([[round(x, 5) for x in pair(s)], [[round(x, 5) for x in y] for y in u]])
                    if s[0] == "end":
                        games[i]["result"] = s[1]
                    else:
                        following[i] = s
                at = following
                if at:
                    host.call("save", batch=[{"id": i, "root": i} for i in at])
                    snapshot = {i: i for i in at}
                step += 1
            emit({"kind": "root", "root": r, "turn": start[1], "value": pair(start), "playouts": list(games.values())})
            host.call("clear")
        emit({"kind": "end", "errors": errors})
        proc.stdin.close()
    raise SystemExit(bool(proc.returncode))


if __name__ == "__main__":
    main()
