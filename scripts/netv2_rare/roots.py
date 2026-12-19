"""RARE labels (PREREG.md): critic-free evidence about moves the network dismisses, from its own self-play.

Games of the frozen net S against itself at temperature 1 (the training temperature). In each game one seat (game id mod 2) gets one root: its first
decision with at least 2 legal actions at or after a turn drawn from [--first-turn, --last-turn]. There:
  - candidate a: among the legal moves with pi_S < --rare at temperature 1, the best of a cheap playout search in sampled worlds (--worlds x --depth turns,
    S's critic). The critic only chooses which move is labelled.
  - reference b: the move S samples there at temperature 1, which is also the move the game goes on with.
  - from the TRUE battle (`real`, evaluation-style), --pairs continuations of a and of b to the end, both sides S at temperature 1; continuation k of a and of b
    share the world's dice and the first reply (deep.playouts shares them between candidates).
A game ends at its root: what comes after it is of no use.
Row: the focal observation (packed, base64), a, b, delta = mean over k of (result_a - result_b) with result 1 win / 0.5 tie / 0 loss, d0 = z_S(a) - z_S(b).
Every attempted root is written down (kind "root" or "void" with the reason), so the share of roots kept is known.

python -m scripts.netv2_rare.roots --net NET --seed S --games N --out OUT.jsonl [--device cuda]"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, evaluate, playouts
from scripts.netv2_ledger.ledger import rng, words

LONG = 400  # turns: play to the end (terminal.py)


def trail(z):
    """The critic's view after each turn of one continuation, without the repeats of the result after the end (the result itself stays, as the last value)."""
    n = len(z)
    while n > 1 and z[n - 2] == z[n - 1]:
        n -= 1
    return [round(float(x), 4) for x in z[:n]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--rare", type=float, default=0.01, help="a move is rare below this probability at temperature 1")
    ap.add_argument("--first-turn", type=int, default=3)
    ap.add_argument("--last-turn", type=int, default=30)
    ap.add_argument("--pick", choices=("critic", "uniform"), default="critic", help="candidate a: best of the cheap search, or uniform among the rare moves (comparator)")
    ap.add_argument("--worlds", type=int, default=16, help="sampled worlds of the candidate search")
    ap.add_argument("--depth", type=int, default=4, help="turns of the candidate search, then S's critic")
    ap.add_argument("--pairs", type=int, default=8, help="paired continuations to the end from the true battle")
    ap.add_argument("--trails", action="store_true", help="also write the critic's view after every turn of each continuation (onetry.py)")
    ap.add_argument("--batch", type=int, default=16, help="games played side by side")
    ap.add_argument("--park", type=int, default=16, help="games wait at their roots until this many can be searched together (changes the speed only)")
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--more", type=Path, help="rows of an earlier run with the same net and seed: --pairs MORE continuations (new dice) of the same two moves at the same positions, without a search")
    ap.add_argument("--foes", type=Path, nargs="+", help="with --more (CAUSE-PREREG.md): --pairs pairs against the net itself and against each of these nets, in sampled worlds and in the true battle")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert not a.foes or a.more
    old = {}
    if a.more:
        with a.more.open() as f:
            cfg = json.loads(f.readline())
            assert cfg["sha"] == hashlib.sha256(a.net.read_bytes()).hexdigest() and all(cfg[k] == str(getattr(a, k)) for k in ("seed", "rare", "first_turn", "last_turn")), "another net, seed or root rule"
            old = {r["id"]: r for r in map(json.loads, f) if r["kind"] == "root" and int(r["id"]) < a.games}
    net = load(a.net, a.device).eval()
    foes = [load(f, a.device).eval() for f in a.foes or ()]
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "sha": hashlib.sha256(a.net.read_bytes()).hexdigest(),
              "row": [[n, str(host.row[n].base), list(host.row[n].shape)] for n in host.row.names]})
        why, why_true, count = Counter(), Counter(), Counter()

        def judge(roots):
            """--foes: both moves to the end in sampled worlds and in the true battle, world k against opponent k % (1 + foes); the rows name the worlds that count"""
            jobs = {i: (r["side"], [(old[i]["a"], r["prior"][old[i]["a"]]), (r["b"], r["prior"][r["b"]])], (int(i), r["side"], 1), r["turn"]) for i, r in roots.items()}
            got = {}
            for cell, real, shift in (("w", False, 800_000_000), ("t", True, 900_000_000)):
                if real:
                    host.call("forget", batch=[{"id": i, "root": i} for i in roots])
                kept, ends = {}, {}
                z = playouts(net, host, jobs, worlds=a.pairs * (1 + len(foes)), depth=LONG, temp=1.0, device=a.device, seed=a.seed + shift, why=why_true if real else why,
                             limit=a.limit, real=real, finish=True, log=ends, other=foes, kept=kept)
                got[cell] = z, kept, ends
            for i, r in roots.items():
                x, b = old[i]["a"], r["b"]
                row = {"kind": "root", "id": i, "a": x, "b": b}
                for cell, (z, kept, ends) in got.items():
                    if z.get(i) is not None:
                        row[cell] = {"k": kept[i], "ra": z[i][x][:, -1].tolist(), "rb": z[i][b][:, -1].tolist(), "ends": ends.get(i), "ta": [trail(y)[:12] for y in z[i][x]], "tb": [trail(y)[:12] for y in z[i][b]]}
                count["roots"] += "w" in row and "t" in row
                emit(row)
            host.call("drop", batch=[{"id": i} for i in roots])

        def label(roots):
            """Search the waiting roots together, play the two moves out and write the rows. The games stand still at their roots meanwhile and are dropped afterwards."""
            host.call("isave", batch=[{"id": i, "root": i, "focal": r["side"]} for i, r in roots.items()])
            jobs = {i: (r["side"], r["rare"], (int(i), r["side"], 0), r["turn"]) for i, r in roots.items()}
            if a.more:
                found = {i: {x: np.full((1, 1), v) for x, v in ((r["b"], 0.0), (old[i]["a"], 1.0))} for i, r in roots.items()}
            elif a.pick == "uniform":  # no search: a uniform draw among the rare moves (its own stream: with the same seed the roots are the same positions as with --pick critic)
                found = {i: {x: np.zeros((1, 1)) for x, _ in r["rare"]} for i, r in roots.items()}
                for i, r in roots.items():
                    x = r["rare"][int(rng(a.seed, 3, int(i), 0).integers(len(r["rare"])))][0]
                    found[i][x][0, 0] = 1.0
            else:
                found = playouts(net, host, jobs, worlds=a.worlds, depth=a.depth, temp=1.0, device=a.device, seed=a.seed, why=why, limit=a.limit)
            if a.foes:
                return judge(roots)
            host.call("forget", batch=[{"id": i, "root": i} for i in roots])  # the true battle is the live game itself (terminal.py's order)
            pairs = {}
            for i, r in roots.items():
                if found[i] is None:
                    continue
                r["q"] = {x: float(z[:, -1].mean()) for x, z in found[i].items()}
                r["a"] = max(r["q"], key=r["q"].get)
                if r["a"] == r["b"]:
                    continue
                pairs[i] = (r["side"], [(r["a"], r["prior"][r["a"]]), (r["b"], r["prior"][r["b"]])], (int(i), r["side"], 1), r["turn"])
            ends = {}
            true = playouts(net, host, pairs, worlds=a.pairs, depth=LONG, temp=1.0, device=a.device, seed=a.seed + (700_000_000 if a.more else 500_000_000), why=why_true,
                            limit=a.limit, real=True, finish=True, log=ends) if pairs else {}
            for i, r in roots.items():
                bad = "worlds" if found[i] is None else "a = b" if r["a"] == r["b"] else "truth" if true.get(i) is None else None
                if bad:
                    count[f"void: {bad}"] += 1
                    emit({"kind": "void", "id": i, "turn": r["turn"], "why": bad, "prior": r["prior"], "b": r["b"], "a": r.get("a")})
                    continue
                za, zb = true[i][r["a"]][:, -1], true[i][r["b"]][:, -1]  # win probability at the end: 0, 0.5 or 1
                count["roots"] += 1
                emit({"kind": "root", "id": i, "turn": r["turn"], "v": r["v"], "obs": r["obs"], "a": r["a"], "b": r["b"],
                      "delta": float((za - zb).mean()), "ra": za.tolist(), "rb": zb.tolist(),
                      "d0": float(np.log(r["prior"][r["a"]]) - np.log(r["prior"][r["b"]])), "pa": r["prior"][r["a"]], "pb": r["prior"][r["b"]],
                      "q": old[i]["q"] if a.more else r["q"], "ends": ends.get(i), **({k: [trail(z) for z in true[i][r[m]]] for k, m in (("ta", "a"), ("tb", "b"))} if a.trails else {})})
            host.call("drop", batch=[{"id": i} for i in roots])

        todo, gens, at = iter(sorted(map(int, old)) if a.more else range(a.games)), {}, {}
        states, waiting = [], {}
        while True:
            fresh = list(islice(todo, a.batch - len(states)))  # a game that has ended, or waits at its root, makes room for a new one
            for g in fresh:
                gens[str(g)], at[str(g)] = rng(a.seed, 1, g, 0), int(rng(a.seed, 2, g, 0).integers(a.first_turn, a.last_turn + 1))
            if fresh:
                states += host.call("new", batch=[{"id": str(g), "seed": words(a.seed, 0, g, 3),
                                                   "teamSeeds": [words(a.seed, 0, g, 1), words(a.seed, 0, g, 2)]} for g in fresh])
            elif not states:
                break
            for s in states:
                if "error" in s:
                    count["game error"] += 1
                    emit({"kind": "error", **s})
                elif "terminal" in s:
                    count["no root (game over first)"] += 1
            states = [s for s in states if "decisions" in s]
            if not states:
                continue
            flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
            chosen, voids = {s["id"]: {} for s in states}, []
            for (s, side, obs), (legal, p, v) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, 1.0), strict=True):
                i = s["id"]
                b = int(gens[i].choice(legal, p=p))
                if i not in chosen:
                    continue
                chosen[i][side] = b
                if side != int(i) % 2 or s["turn"] < at[i] or len(legal) < 2 or not s["joint"]:
                    continue
                del chosen[i]  # its root is reached: the rest of this game is of no use
                prior = {int(x): float(q) for x, q in zip(legal, p)}
                rare = [(x, q) for x, q in prior.items() if q < a.rare]
                if a.more and (obs, b, s["turn"]) != (old[i]["obs"], old[i]["b"], old[i]["turn"]):
                    count["void: not the same position"] += 1
                    emit({"kind": "void", "id": i, "turn": s["turn"], "why": "not the same position"})
                    voids.append({"id": i})
                elif rare:
                    waiting[i] = {"side": side, "obs": obs, "prior": prior, "rare": rare, "b": b, "turn": s["turn"], "v": v}
                else:
                    count["void: no rare move"] += 1
                    emit({"kind": "void", "id": i, "turn": s["turn"], "why": "no rare move"})
                    voids.append({"id": i})
            if voids:
                host.call("drop", batch=voids)
            if len(waiting) >= a.park:
                label(waiting)
                waiting = {}
            states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()]) if chosen else []
        if waiting:
            label(waiting)
        count["games"] = a.games
        emit({"kind": "end", "count": dict(count), "why": dict(why.most_common()), "why_true": dict(why_true.most_common())})
        proc.stdin.close()


if __name__ == "__main__":
    main()
