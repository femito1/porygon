"""THIRD (PREREG.md): does a third, different simulated opponent make our search pick better moves against a player that none of them is?

Games of our network against a JUDGE network that no arm of the search knows. One decision of ours a game, the first that the live bot would search at or after a random turn, is searched with 64 worlds against each of
the simulated opponents (ours, P4, G9s): every arm is a choice among these worlds, scored by the live bot's rule. Where the arms pick different moves, each picked move is played to the end of the TRUE battle,
3 of 4 times against the judge and once against ourselves, with the same dice for all the moves.

python -m scripts.netv2_third.measure --net NET --others P4 G9s --judge JUDGE --seed S --games N --out OUT.jsonl"""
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
from scripts.netv2_ledger.deep import PackedHost, evaluate_by, playouts
from scripts.netv2_ledger.ledger import rng, words

WORLDS, DEPTH, TAU, LEAST = 64, 8, .01, .01  # the live bot: worlds, turns (equal weights), weight of the log prior, smallest prior searched
ARMS = {"S": (64, 0, 0), "M2": (32, 32, 0), "M3": (22, 21, 21), "SG": (32, 0, 32), "PG": (0, 32, 32), "all": (64, 64, 64)}  # worlds against ours, P4, G9s; M2 is the live bot


def picks(q, kept, prior):
    """The move of every arm; None for an arm with less than half of its worlds. q: move -> value of each kept world; world k is number k // 3 against opponent k % 3."""
    kept, out = np.array(kept), {}
    for arm, n in ARMS.items():
        use = np.array([k // 3 < n[k % 3] for k in kept])
        if 2 * use.sum() < sum(n):
            out[arm] = None
            continue
        score = {x: float(v[use].mean()) + TAU * np.log(max(prior[x], 1e-12)) for x, v in q.items()}
        out[arm] = max(score, key=score.get)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--others", type=Path, nargs=2, required=True)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--last-turn", type=int, default=30)
    ap.add_argument("--ends", type=int, default=32, help="battles to the end for each picked move")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--park", type=int, default=8)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net, judge, *others = (load(f, a.device).eval() for f in (a.net, a.judge, *a.others))
    tmp = a.out.with_suffix(".part")
    with tmp.open("w") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        why, why_true, count = Counter(), Counter(), Counter()

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "sha": [hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in (a.net, *a.others, a.judge)]})

        def search(roots):
            host.call("isave", batch=[{"id": i, "root": i, "focal": r["side"]} for i, r in roots.items()])
            jobs = {i: (r["side"], list(r["menu"].items()), (int(i), r["side"], 0), r["turn"]) for i, r in roots.items()}
            kept = {}
            z = playouts(net, host, jobs, worlds=3 * WORLDS, depth=DEPTH, temp=.5, first=1.0, later=1.0, device=a.device, seed=a.seed, why=why, limit=a.limit, other=others, kept=kept)
            host.call("forget", batch=[{"id": i, "root": i} for i in roots])
            split = {}
            for i, r in roots.items():
                q = {x: v.mean(1) for x, v in z[i].items()} if z[i] is not None else None
                r["picks"] = picks(q, kept[i], r["menu"]) if q else dict.fromkeys(ARMS)
                if r["picks"]["M2"] is None or r["picks"]["M3"] is None:  # only the two arms of the rule can void a decision
                    count["void: worlds"] += 1
                    emit({"kind": "void", "id": i, "turn": r["turn"], "why": "worlds", "picks": r["picks"], "worlds": [sum(k % 3 == o for k in kept[i]) for o in range(3)] if q else None})
                    continue
                r["made"] = set(r["picks"].values()) - {None}
                r["q"] = {x: [round(float(np.mean(v[[k % 3 == o for k in kept[i]]])), 4) if any(k % 3 == o for k in kept[i]) else None for o in range(3)] for x, v in q.items()}
                if len(r["made"]) > 1:
                    split[i] = r
                else:
                    count["same"] += 1
                    emit({"kind": "same", "id": i, "turn": r["turn"], "v": r["v"], "menu": r["menu"], "q": r["q"], "picks": r["picks"]})
            jobs = {i: (r["side"], [(x, r["menu"][x]) for x in sorted(r["made"])], (int(i), r["side"], 1), r["turn"]) for i, r in split.items()}
            kept = {}
            z = playouts(net, host, jobs, worlds=a.ends, depth=400, temp=.5, device=a.device, seed=a.seed + 900_000_000, why=why_true, limit=a.limit, real=True, finish=True, other=[judge] * 3, kept=kept) if jobs else {}
            for i, r in split.items():
                row = {"id": i, "turn": r["turn"], "v": r["v"], "menu": r["menu"], "q": r["q"], "picks": r["picks"]}
                if z[i] is None or sum(k % 4 > 0 for k in kept[i]) < a.ends // 2:
                    count["void: ends"] += 1
                    emit({"kind": "void", "why": "ends", **row})
                    continue
                count["split"] += 1
                emit({"kind": "split", **row, "k": kept[i], "won": {x: v[:, -1].tolist() for x, v in z[i].items()}})
            host.call("drop", batch=[{"id": i} for i in roots])

        todo, gens, at, states, waiting = iter(range(a.games)), {}, {}, [], {}
        while True:
            fresh = list(islice(todo, a.batch - len(states)))
            for g in fresh:
                gens[str(g)], at[str(g)] = rng(a.seed, 1, g, 0), int(rng(a.seed, 2, g, 0).integers(1, a.last_turn + 1))
            if fresh:
                states += host.call("new", batch=[{"id": str(g), "seed": words(a.seed, 0, g, 3), "teamSeeds": [words(a.seed, 0, g, 1), words(a.seed, 0, g, 2)]} for g in fresh])
            elif not states:
                break
            for s in states:
                if "error" in s:
                    count["game error"] += 1
                    emit({"kind": "error", **s})
                elif "terminal" in s:
                    count["over first"] += 1
            states = [s for s in states if "decisions" in s]
            if not states:
                continue
            flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
            chosen = {s["id"]: {} for s in states}
            for (s, side, _), (legal, p, v) in zip(flat, evaluate_by([net, judge], [int(d != int(s["id"]) % 2) for s, d, _ in flat], host, [o for *_, o in flat], a.device, .5), strict=True):
                i = s["id"]
                x = int(gens[i].choice(legal, p=p))
                if i not in chosen:
                    continue
                chosen[i][side] = x
                menu = {int(m): float(q) for m, q in zip(legal, p) if q >= LEAST}
                if side == int(i) % 2 and s["turn"] >= at[i] and len(menu) > 1 and s["joint"]:
                    del chosen[i]  # its one decision is reached: the rest of this game is of no use
                    waiting[i] = {"side": side, "menu": menu, "turn": s["turn"], "v": float(v)}
            if len(waiting) >= a.park:
                search(waiting)
                waiting = {}
            states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()]) if chosen else []
        if waiting:
            search(waiting)
        emit({"kind": "end", "count": dict(count), "why": dict(why.most_common(12)), "why_true": dict(why_true.most_common(12))})
        proc.stdin.close()
    tmp.rename(a.out)


if __name__ == "__main__":
    main()
