"""What would better guesses about the opponent's sets be worth? The decisions of the finished pilot (terminal.py; scripts/netv2_terminal) are reached again by the same seeds and searched
8 turns deep in worlds that hold (seen) the real sets of the Pokemon already seen, or (all) also the real rest of the team. The true value of every move is already in the pilot's files.
python -m scripts.netv2_ledger.belief --net NET --pilot DIR --shard K --device cuda --out FILE;  python -m scripts.netv2_ledger.belief --score DIR_OF_OUT --pilot DIR"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

SEED, GAMES, WORLDS, DEPTH, RATE, TAU = 8301000, 25, 64, 8, .15, .01
KINDS = ("seen", "all")


def make(a):
    from porygon.v2.model import load
    from scripts.netv2_ledger.deep import PackedHost, evaluate, playouts
    from scripts.netv2_ledger.ledger import rng, words
    net, seed = load(a.net, a.device).eval(), SEED + a.shard
    known = {}
    for x in map(json.loads, (a.pilot / "done" / f"{a.shard}.jsonl").open()):
        if x["kind"] == "root":
            known[x["id"], x["turn"]] = x["prior"]
    with a.out.open("x") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        why, n, off, errors = Counter(), 0, 0, 0
        for start in range(0, GAMES, 8):
            ids = range(start, min(GAMES, start + 8))
            gens = {str(g): rng(seed, 1, g, 0) for g in ids}
            states = host.call("new", batch=[{"id": str(g), "seed": words(seed, 0, g, 3), "teamSeeds": [words(seed, 0, g, 1), words(seed, 0, g, 2)]} for g in ids])
            step = 0
            while states:
                errors += sum("error" in s for s in states)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen, jobs = {}, {}
                for (s, side, _), (legal, p, _) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, .5), strict=True):
                    i = s["id"]
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    if s["joint"] and side == int(i) % 2 and (i, s["turn"]) in known:
                        menu, old = [(int(x), float(q)) for x, q in zip(legal, p) if q >= .01], known[i, s["turn"]]
                        if {str(x) for x, _ in menu} != set(old) or max(abs(q - old[str(x)]) for x, q in menu) > .01:
                            off += 1  # the game has left the pilot's path (rounding on another machine)
                            continue
                        jobs[i] = (side, menu, (int(i), side, step), s["turn"])
                if jobs:
                    host.call("isave", batch=[{"id": i, "root": i, "focal": j[0]} for i, j in jobs.items()])
                    found = {k: playouts(net, host, jobs, worlds=WORLDS, depth=DEPTH, temp=.5, device=a.device, seed=seed, why=why, limit=2048, know=None if k == "drawn" else k) for k in ("drawn", *KINDS)}
                    host.call("forget", batch=[{"id": i, "root": i} for i in jobs])
                    for i, j in jobs.items():
                        n += 1
                        print(json.dumps({"id": i, "turn": j[3], "q": {k: None if f[i] is None else {x: f[i][x].mean(0).round(6).tolist() for x, _ in j[1]} for k, f in found.items()}}), file=out, flush=True)
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
        print(json.dumps({"end": True, "roots": n, "known": len(known), "off_path": off, "errors": errors, "why": dict(why.most_common())}), file=out, flush=True)
        proc.stdin.close()


def score(a):
    rows, games, info = [], {}, Counter()
    for f in sorted(a.score.glob("*.jsonl"), key=lambda f: int(f.stem)):
        k, r = int(f.stem), [json.loads(x) for x in f.open()]
        assert r[-1].get("end") and not r[-1]["errors"], f
        info.update({"shards": 1, **{c: r[-1][c] for c in ("roots", "known", "off_path")}})
        pilot = [json.loads(x) for x in (a.pilot / "done" / f"{k}.jsonl").open()]
        for x in pilot:
            if x["kind"] == "game":
                games[k, x["id"]] = len(games)
        truth = {(x["id"], x["turn"]): x for x in pilot if x["kind"] == "root"}
        for x in r[:-1]:
            if any(q is None for q in x["q"].values()):
                info["void"] += 1
                continue
            t = truth[x["id"], x["turn"]]
            moves = list(t["prior"])
            p, real = np.array([t["prior"][m] for m in moves]), np.array([np.mean(t["truth"][m]) / 2 for m in moves])
            halves = np.array([[np.mean(t["truth"][m][s::2]) / 2 for m in moves] for s in (0, 1)])
            picks = {c: int(np.argmax(np.array([np.mean(q[m]) for m in moves]) + TAU * np.log(p))) for c, q in x["q"].items()}  # the mean over 8 turns, as the bot plays
            rows.append((games[k, x["id"]], *(real[picks[c]] for c in ("drawn", *KINDS)), (halves[0][halves[1].argmax()] + halves[1][halves[0].argmax()]) / 2,
                         *(picks[c] != picks["drawn"] for c in KINDS)))
    z, n = np.array(rows), len(games)
    print(dict(info), n, "games")
    g = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000)
    for name, d in (("real sets of the seen Pokemon", z[:, 2] - z[:, 1]), ("all real sets", z[:, 3] - z[:, 1]), ("all minus seen", z[:, 3] - z[:, 2]), ("the best move by the truth", z[:, 4] - z[:, 1])):
        total = 100 * np.bincount(z[:, 0].astype(int), weights=d, minlength=n) / RATE
        lo, hi = np.quantile(g @ total / n, [.025, .975])
        print(f"{name:32s} {total.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}] points per game over the drawn sets")
    print("other move than with drawn sets:", {c: round(100 * z[:, 5 + i].mean(), 1) for i, c in enumerate(KINDS)}, "% of decisions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--shard", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--score", type=Path)
    args = ap.parse_args()
    score(args) if args.score else make(args)
