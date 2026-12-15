"""Which search estimate picks the better move? At randomly chosen decisions of raw-network games, every plausible move is played to the END of the
battle in many sampled worlds (what a player may know), both sides by the network. The focal player's win probability after 1, 2, 3 ... turns and
the final result are kept per world, so one run holds every search depth at once. The same moves are then played to the end from the TRUE battle
with independent dice: an unbiased value of each move, to judge the picks (terminal_score.py). The games themselves go on with the raw network.

--picks FILE (confirmation): only the moves picked by the methods in FILE are played from the true battle, and only where the picks differ."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, evaluate, playouts
from scripts.netv2_ledger.ledger import rng, words

HORIZONS = (1, 2, 3, 4, 6, 8, 12, 16)  # turns; the end of the battle is added as the last column
LONG = 400
TAU = 0.01  # of the live search: estimate + TAU log(prior)


def method_picks(methods, q, p):
    """methods: name -> weight of each column of q [moves, columns], the mean over worlds. Returns name -> index of the picked move."""
    return {m: int(np.argmax(q @ np.array(w) + TAU * np.log(p))) for m, w in methods.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--rate", type=float, default=0.15, help="chance that a decision becomes a root")
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--truth", type=int, default=128)
    ap.add_argument("--picks", type=Path)
    ap.add_argument("--min-prob", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net = load(a.net, a.device).eval()
    methods = json.loads(a.picks.read_text()) if a.picks else None
    keep = [h - 1 for h in HORIZONS] + [LONG - 1]
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "horizons": [*HORIZONS, "end"], "sha": hashlib.sha256(a.net.read_bytes()).hexdigest()})
        errors, seen, roots, void, why, why_true = 0, 0, 0, Counter(), Counter(), Counter()
        for start in range(0, a.games, a.batch):
            ids = range(start, min(a.games, start + a.batch))
            gens = {str(g): rng(a.seed, 1, g, 0) for g in ids}
            pick = {str(g): rng(a.seed, 2, g, 0) for g in ids}
            states = host.call("new", batch=[{"id": str(g), "seed": words(a.seed, 0, g, 3),
                                              "teamSeeds": [words(a.seed, 0, g, 1), words(a.seed, 0, g, 2)]} for g in ids])
            step = 0
            while states:
                for s in states:
                    if "error" in s:
                        errors += 1
                        emit({"kind": "error", **s})
                    elif "terminal" in s:
                        errors += not s["terminal"]  # cut off by the host
                        emit({"kind": "game", "id": s["id"], "turn": s["turn"]})
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen, jobs, value = {}, {}, {}
                for (s, side, _), (legal, p, v) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, a.temperature), strict=True):
                    i = s["id"]
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= a.min_prob]
                    if s["joint"] and side == int(i) % 2 and len(menu) >= 2:  # one player per game
                        seen += 1
                        if pick[i].random() < a.rate:
                            jobs[i] = (side, menu, (int(i), side, step), s["turn"])
                            value[i] = v
                if jobs:
                    host.call("isave", batch=[{"id": i, "root": i, "focal": j[0]} for i, j in jobs.items()])
                    kw = {"depth": LONG, "temp": a.temperature, "device": a.device, "limit": a.limit, "finish": True}
                    ends, true_ends = {}, {}
                    found = playouts(net, host, jobs, worlds=a.worlds, seed=a.seed, why=why, log=ends, **kw)
                    host.call("forget", batch=[{"id": i, "root": i} for i in jobs])
                    good, picks = {i: j for i, j in jobs.items() if found[i] is not None}, {}
                    if methods:
                        for i, (side, menu, key, turn) in list(good.items()):
                            at = method_picks(methods, np.array([found[i][x][:, keep].mean(0) for x, _ in menu]), np.array([p for _, p in menu]))
                            picks[i] = {m: menu[j][0] for m, j in at.items()}
                            good[i] = (side, [m for m in menu if m[0] in picks[i].values()], key, turn)
                            if len(good[i][1]) == 1:
                                del good[i]
                    true = playouts(net, host, good, worlds=a.truth, seed=a.seed + 500_000_000, why=why_true, real=True, log=true_ends, **kw) if good else {}
                    for i, (_, menu, _, turn) in jobs.items():
                        bad = "worlds" if found[i] is None else "truth" if i in good and true[i] is None else None
                        if bad:
                            void[bad] += 1
                            emit({"kind": "void", "id": i, "turn": turn, "v": value[i], "why": bad, "ends": ends.get(i), "true_ends": true_ends.get(i), "prior": dict(menu)})
                            continue
                        roots += 1
                        emit({"kind": "root", "id": i, "ends": ends[i], "true_ends": true_ends.get(i), **({"picks": picks[i]} if methods else {}), "turn": turn, "v": value[i], "old": chosen[i][jobs[i][0]], "prior": dict(menu),
                              "q": {x: found[i][x][:, keep].mean(0).tolist() for x, _ in menu} if methods else {x: found[i][x][:, keep].round(6).tolist() for x, _ in menu},
                              "truth": {x: (z[:, LONG - 1] * 2).round().astype(int).tolist() for x, z in true[i].items()} if i in good else None})  # 0 loss, 1 tie, 2 win
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
        emit({"kind": "end", "errors": errors, "decisions": seen, "roots": roots, "void": dict(void), "why": dict(why.most_common()), "why_true": dict(why_true.most_common())})
        proc.stdin.close()


if __name__ == "__main__":
    main()
