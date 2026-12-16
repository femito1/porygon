"""Playout search for a player who may not cheat. Every sampled world becomes a complete two-player battle (host.js op `world`): hidden teams are
redrawn from what the player has seen, and the opponent is the full network looking at the battle from ITS side. Each plausible own move is
played in every world, then both sides go on with the network for `depth` turns, and the player's critic (or the end of the battle) scores the
position reached. Worlds, the first reply and all random numbers are shared by the candidate moves.

`python -m scripts.netv2_ledger.deep` plays it against the raw network on the teams honest.py draws from the same seed, seats swapped."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import batch_to_tensors, load
from porygon.v2.spec import v21_view
from scripts.netv2_ledger.honest import SEATS
from scripts.netv2_ledger.ledger import DTYPES, Host, rng, words


class PackedHost(Host):
    """host.js sending each observation as one base64 string (3 times less time on the pipe than lists of numbers)."""

    def __init__(self, proc, own_tera, fast=False):
        super().__init__(proc, own_tera)
        self.row = np.dtype([(n, DTYPES[d], tuple(s)) for n, d, s in self.call("hello", ownTera=own_tera, pack=True, fast=fast)])


@torch.no_grad()
def evaluate(net, host, observations, device, temp):
    """(legal actions, their probabilities at temperature `temp`, win probability) for each first-person observation."""
    rows = np.frombuffer(b"".join(base64.b64decode(o) for o in observations), dtype=host.row)
    arrays = {n: rows[n].copy() for n in host.fields}
    if host.own_tera and not getattr(net, "own_tera_visible", False):
        arrays = v21_view(arrays)
    result = []
    for b in range(0, len(rows), 512):
        part = {n: x[b:b + 512] for n, x in arrays.items()}
        out = net(batch_to_tensors(part, device), aux=False)
        logits = out["logits"].float().cpu().numpy().astype(np.float64)
        values = (out["value"].float().cpu().numpy().astype(np.float64).reshape(-1) + 1) / 2
        for row, mask, value in zip(logits, part["action_mask"], values, strict=True):
            legal = np.flatnonzero(mask)
            w = np.exp((row[legal] - row[legal].max()) / temp)
            result.append((legal, w / w.sum(), float(value)))
    return result


def playouts(net, host, jobs, *, worlds, depth, temp, device, seed, why=None, limit=768, real=False, log=None, finish=False, deadline=None, least=.5, know=None):
    """jobs: root id -> (focal seat, [(action, prior)], rng key, turn). Returns root id -> {action: array [valid worlds, depth]} of the
    focal player's win probability after 1..depth turns. A switch that the world forbids (a trap) is scored through what the network then does, as in a
    real battle. `deadline` (time.monotonic()): stop there, every unfinished root is None. `real`: every world is the true battle (to judge a choice, never to make one).
    `know` ('seen' or 'all'): the worlds hold the opponent's real sets, for the Pokemon already seen or for all (belief.py, never to play).
    `log` (a dict) gets for every root {action: [worlds whose battle really ended, worlds that refused the first choice]}.
    `finish`: only worlds in which every candidate's battle really ended count. A world counts only if every candidate could be played in it; None if fewer than `least` of the worlds do. `why` counts what failed."""
    why = Counter() if why is None else why
    turns = {r: j[3] for r, j in jobs.items()}
    out = {}
    roots, size = [], 0
    groups = []
    for r, (_, menu, _, _) in jobs.items():  # the simulator holds one live battle per fork
        if roots and size + worlds * len(menu) > limit:
            groups.append(roots)
            roots, size = [], 0
        roots.append(r)
        size += worlds * len(menu)
    if roots:
        groups.append(roots)
    for group in groups:
        made = host.call("world", batch=[{"id": f"{r}@{k}", "root": r, "seed": words(seed, 3, *jobs[r][2], k),
                                          "worldSeed": words(seed, 5, *jobs[r][2], k), **({"real": True, "focal": jobs[r][0]} if real else {}), **({"know": know} if know else {})} for r in group for k in range(worlds)])
        why.update("in Showdown: " + w["refused"][:80] for w in made if w.get("refused"))
        why.update("world: " + (w.get("error") or w.get("reason"))[:90] for w in made if not w.get("sampled"))
        made = [w for w in made if w.get("sampled")]
        forks = []
        if made:
            asked = [w for w in made if w["obs"]]  # nobody asks the opponent when only we replace a fainted Pokemon
            views = {w["id"]: ev for w, ev in zip(asked, evaluate(net, host, [w["obs"] for w in asked], device, temp) if asked else [], strict=True)}
            for w in made:
                r, k = w["id"].rsplit("@", 1)
                focal, menu, key, _ = jobs[r]
                reply = []
                if w["id"] in views:
                    legal, p, _ = views[w["id"]]
                    reply = [{"side": 1 - focal, "action": int(rng(seed, 6, *key, int(k)).choice(legal, p=p))}]
                forks += [{"id": f"{w['id']}:{x}", "root": w["id"], "seed": words(seed, 3, *key, int(k)),
                           "choices": sorted([{"side": focal, "action": x}, *reply], key=lambda c: c["side"])} for x, _ in menu]
        split = lambda i: (*i.rsplit(":", 1)[0].rsplit("@", 1), int(i.rsplit(":", 1)[1]))  # noqa: E731
        trail, bad, step = {f["id"]: [] for f in forks}, set(), 0
        last = {}  # the turn of each fork's latest counted position: after a rejected choice both players can be asked again in the same turn
        states = host.call("fork", batch=forks) if forks else []
        if states:
            host.call("forget", batch=[{"id": w["id"], "root": w["id"]} for w in made])
        while states:
            if deadline is not None and time.monotonic() > deadline:
                host.call("drop", batch=[{"id": s["id"]} for s in states])
                return {**out, **{r: None for r in jobs if r not in out}}
            live = []
            for s in states:
                r, k, _ = split(s["id"])
                focal = jobs[r][0]
                if log is not None:
                    tell = log.setdefault(r, {x: [0, 0] for x, _ in jobs[r][1]})[split(s["id"])[2]]
                    tell[0] += bool(s.get("terminal"))
                    tell[1] += step == 0 and focal in (s.get("rejected") or ())
                if "error" in s:
                    bad.add((r, k))
                    why[f"step {min(step, 1)}: {s['error'][:90]}"] += 1
                elif finish and s.get("terminal") is False:
                    bad.add((r, k))
                    why["cut off: rounds"] += 1
                elif "terminal" in s:
                    z = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[focal])
                    trail[s["id"]] += [z] * (depth - len(trail[s["id"]]))
                else:
                    live.append(s)
            flat = [(s, d["side"], d["obs"]) for s in live for d in s["decisions"]]
            go, drop = {}, []
            if flat:
                for (s, side, _), (legal, p, v) in zip(flat, evaluate(net, host, [o for *_, o in flat], device, temp), strict=True):
                    r, k, _ = split(s["id"])
                    focal, _, key, _ = jobs[r]
                    if s["joint"] and side == focal and s["turn"] > last.get(s["id"], turns[r]):
                        last[s["id"]] = s["turn"]
                        trail[s["id"]].append(v)
                    x = int(rng(seed, 4, *key, int(k), step, side).choice(legal, p=p))
                    go.setdefault(s["id"], []).append({"side": side, "action": x})
            for i in [i for i in go if len(trail[i]) >= depth]:
                del go[i]
                if finish:
                    bad.add(split(i)[:2])
                    why["cut off: turns"] += 1
                drop.append({"id": i})
            if drop:
                host.call("drop", batch=drop)
            states = host.call("step", batch=[{"id": i, "choices": sorted(c, key=lambda c: c["side"])} for i, c in go.items()]) if go else []
            step += 1
        for r in group:
            _, menu, _, _ = jobs[r]
            good = [k for k in range(worlds) if (r, str(k)) not in bad and all(len(trail.get(f"{r}@{k}:{x}", ())) == depth for x, _ in menu)]
            out[r] = {x: np.array([trail[f"{r}@{k}:{x}"] for k in good]) for x, _ in menu} if len(good) >= least * worlds else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--worlds", type=int, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--mean", action="store_true", help="score a playout by the mean of the critic after 1..depth turns, not by the last one")
    ap.add_argument("--replace", action="store_true", help="also search which Pokemon replaces a fainted one")
    ap.add_argument("--fast", action="store_true", help="play the sampled worlds in the Rust simulator (rust/pikanode)")
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--min-prob", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net = load(a.net, a.device).eval()
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), a.fast)

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "sha": hashlib.sha256(a.net.read_bytes()).hexdigest()})
        errors, void, why = 0, [0, 0], Counter()
        for start in range(0, a.pairs, a.batch):
            ids = [(p, seat) for p in range(start, min(a.pairs, start + a.batch)) for seat in (0, 1)]
            focal = {f"{p}:{s}": s for p, s in ids}
            gens = {f"{p}:{s}": rng(a.seed, 1, p, s) for p, s in ids}
            stats = {i: [0, 0] for i in focal}
            states = host.call("new", batch=[{"id": f"{p}:{s}", "seed": words(a.seed, 0, p, 3 + s),
                                              "teamSeeds": [words(a.seed, 0, p, 1), words(a.seed, 0, p, 2)]} for p, s in ids])
            step = 0
            while states:
                for s in states:
                    if "error" in s:
                        errors += 1
                        emit({"kind": "error", **s})
                    elif "terminal" in s:
                        z = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[focal[s["id"]]])
                        emit({"kind": "game", "id": s["id"], "turn": s["turn"], "score": z, "searched": stats[s["id"]][0], "changed": stats[s["id"]][1]})
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen, jobs = {}, {}
                for (s, side, _), (legal, p, v) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, a.temperature), strict=True):
                    i = s["id"]
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= a.min_prob]
                    if side == focal[i] and len(menu) >= 2 and (s["joint"] or (a.replace and max(legal) < 6)):
                        jobs[i] = (side, menu, (*map(int, i.split(":")), step), s["turn"] + (not s["joint"]))  # a replacement first completes its own turn
                        s["value"] = v
                host.call("isave", batch=[{"id": i, "root": i, "focal": focal[i]} for i in jobs])
                found = playouts(net, host, jobs, worlds=a.worlds, depth=a.depth, temp=a.temperature, device=a.device, seed=a.seed, why=why)
                host.call("forget", batch=[{"id": i, "root": i} for i in jobs])
                for s in states:
                    i = s["id"]
                    if i not in jobs:
                        continue
                    if found[i] is None:
                        void[not s["joint"]] += 1  # after a pivot move the importer cannot rebuild the battle: the raw network chooses
                        continue
                    seat, menu, _, _ = jobs[i]
                    score = {x: float((found[i][x].mean() if a.mean else found[i][x][:, -1].mean()) + a.tau * np.log(p)) for x, p in menu}
                    best, old = max(score, key=score.get), chosen[i][seat]
                    stats[i][0] += 1
                    stats[i][1] += best != old
                    emit({"kind": "root", "id": i, "replace": not s["joint"], "turn": s["turn"], "v": round(s["value"], 4), "worlds": len(found[i][best]), "old": old, "best": best,
                          "prior": {x: round(p, 4) for x, p in menu}, "q": {x: found[i][x].mean(0).round(4).tolist() for x, _ in menu}})
                    chosen[i][seat] = best
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
        emit({"kind": "end", "errors": errors, "void_roots": void[0], "void_switches": void[1], "why": dict(why.most_common())})
        proc.stdin.close()


if __name__ == "__main__":
    main()
