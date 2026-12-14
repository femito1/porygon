"""Upper bound on exact one-turn search: the raw network against itself plus universes forked from the TRUE state.

Every focal joint decision scores each plausible own move by the mean critic value after one exact turn (opposing
moves from the network, fresh dice), then plays argmax of score + tau * log(prior). Forced switches are raw. The focal
side sees the hidden team through the fork, so this is a bound and never a bot. Teams are played twice with seats swapped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.ledger import Host, evaluate, rng, words

WIN = {"p1": 1.0, "p2": 0.0}


def sharpen(ev, temp):
    legal, p, v = ev
    q = p ** (1 / temp)
    return legal, q / q.sum(), v


def score(net, host, states, device, temp):
    flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
    out = {}
    if flat:
        for (i, side, _), ev in zip(flat, evaluate(net, host, [o for *_, o in flat], device), strict=True):
            out.setdefault(i, {})[side] = sharpen(ev, temp)
    return out


def pick(ev, gen):
    return int(gen.choice(ev[0], p=ev[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--universes", type=int, default=12)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--min-prob", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--leaf", choices=("own", "both"), default="own")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net = load(a.net, a.device)
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = Host(proc, bool(getattr(net, "own_tera_visible", False)))
        errors = 0

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}})
        for start in range(0, a.pairs, a.batch):
            focal, states = {}, []
            for p in range(start, min(a.pairs, start + a.batch)):
                for seat in (0, 1):
                    teams = [words(a.seed, 0, p, 1), words(a.seed, 0, p, 2)]
                    i = f"{p}:{seat}"
                    focal[i] = seat
                    states.append({"id": i, "seed": words(a.seed, 0, p, 3 + seat), "teamSeeds": teams})
            gens = {i: rng(a.seed, 1, *map(int, i.split(":"))) for i in focal}
            stats = {i: [0, 0, 0.0] for i in focal}  # searched decisions, changed choices, claimed gain
            states, step = host.call("new", batch=states), 0
            while states:
                for s in states:
                    if "error" in s:
                        errors += 1
                        emit({"kind": "error", **s})
                    elif "terminal" in s:
                        z = WIN.get(s["winner"], .5) if s["terminal"] else .5
                        seat = focal[s["id"]]
                        emit({"kind": "game", "id": s["id"], "turn": s["turn"], "score": z if seat == 0 else 1 - z,
                              "searched": stats[s["id"]][0], "changed": stats[s["id"]][1], "claimed": round(stats[s["id"]][2], 4)})
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                evs = score(net, host, states, a.device, a.temperature)
                chosen = {s["id"]: {side: pick(evs[s["id"]][side], gens[s["id"]]) for side in sorted(evs[s["id"]])} for s in states}
                forks, menus = [], {}
                for s in states:
                    i, seat = s["id"], focal[s["id"]]
                    if not s["joint"]:
                        continue
                    legal, p, _ = evs[i][seat]
                    menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= a.min_prob]
                    if len(menu) < 2:
                        continue
                    menus[i] = menu
                    host.call("save", batch=[{"id": i, "root": i}])
                    key = [*map(int, i.split(":")), step]
                    for k in range(a.universes):  # the same reply and dice seed for every candidate
                        g = rng(a.seed, 2, *key, k)
                        reply, seed = pick(evs[i][1 - seat], g), words(a.seed, 3, *key, k)
                        for x, _ in menu:
                            forks.append({"id": f"{i}:{x}:{k}", "root": i, "seed": seed, "choices": sorted(
                                [{"side": seat, "action": x}, {"side": 1 - seat, "action": reply}], key=lambda c: c["side"])})
                values = {}
                for b in range(0, len(forks), 512):
                    part = forks[b:b + 512]
                    fgen = {f["id"]: rng(a.seed, 4, *map(int, f["id"].split(":")), step) for f in part}
                    kids = host.call("fork", batch=part)
                    while kids:
                        live = []
                        for c in kids:
                            if "error" in c:
                                errors += 1
                            elif "terminal" in c:
                                values[c["id"]] = WIN.get(c["winner"], .5)
                            else:
                                live.append(c)
                        kev = score(net, host, live, a.device, a.temperature)
                        done = [c["id"] for c in live if c["joint"]]
                        for c in done:
                            v0, v1 = kev[c][0][2], 1 - kev[c][1][2]
                            seat = focal[c.rsplit(":", 2)[0]]
                            values[c] = (v0 + v1) / 2 if a.leaf == "both" else (v0, v1)[seat]
                        if done:
                            host.call("drop", batch=[{"id": c} for c in done])
                        go = [{"id": c["id"], "choices": [{"side": d, "action": pick(kev[c["id"]][d], fgen[c["id"]])}
                                                          for d in sorted(kev[c["id"]])]} for c in live if not c["joint"]]
                        kids = host.call("step", batch=go) if go else []
                for i, menu in menus.items():
                    host.call("forget", batch=[{"id": i, "root": i}])
                    seat, q = focal[i], {}
                    for x, prior in menu:
                        v = [values[f"{i}:{x}:{k}"] for k in range(a.universes) if f"{i}:{x}:{k}" in values]
                        if v:
                            m = float(np.mean(v))
                            q[x] = (m if seat == 0 else 1 - m, prior)
                    if not q:
                        continue
                    best = max(q, key=lambda x: q[x][0] + a.tau * np.log(q[x][1]))
                    old = chosen[i][seat]
                    stats[i][0] += 1
                    stats[i][1] += best != old
                    if old in q:
                        stats[i][2] += q[best][0] - q[old][0]
                    chosen[i][seat] = best
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]}
                                                  for i, c in chosen.items()])
                step += 1
        emit({"kind": "end", "errors": errors})
        proc.stdin.close()


if __name__ == "__main__":
    main()
