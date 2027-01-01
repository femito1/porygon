"""Playout search for a player who may not cheat. Every sampled world becomes a complete two-player battle (host.js op `world`): hidden teams are
redrawn from what the player has seen, and the opponent is the full network looking at the battle from ITS side. Each plausible own move is
played in every world, then both sides go on with the network for `depth` turns, and the player's critic (or the end of the battle) scores the
position reached. Worlds, the first reply and all random numbers are shared by the candidate moves.

`python -m scripts.netv2_ledger.deep` plays it against the raw network on the teams honest.py draws from the same seed, seats swapped."""
from __future__ import annotations

import argparse
import base64
import gzip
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
        arrays |= {"tera": rows["tera_v21"].copy(), "tera_p": rows["tera_p_v21"].copy()}  # the exact v2.1 columns; v21_view errs under Illusion
    result = []
    for b in range(0, len(rows), 512):
        part = {n: x[b:b + 512] for n, x in arrays.items()}
        out = net(batch_to_tensors(part, device), aux=False)
        logits = out["logits"].float().cpu().numpy().astype(np.float64)
        values = (out["value"].float().cpu().numpy().astype(np.float64).reshape(-1) + 1) / 2
        for row, mask, value in zip(logits, part["action_mask"], values, strict=True):
            legal = np.flatnonzero(mask) if mask.any() else np.arange(len(mask))  # no legal move known (a copied disguise, ...): any, the simulator makes it a valid or the default one
            w = np.exp((row[legal] - row[legal].max()) / temp)
            result.append((legal, w / w.sum(), float(value)))
    return result


def counterpart(legal, p, least):
    """What --counter adds to the menu (scripts/netv2_counter): if the network's favourite is a move, the same move with (or without) Terastallizing, when that is legal but below `least`; it pays the
    price of a prior of `least`. [] if there is none."""
    top = int(legal[int(np.argmax(p))])
    other = top + 16 if 6 <= top <= 9 else top - 16 if 22 <= top <= 25 else None
    return [(x, least) for x, q in zip(map(int, legal), p) if x == other and q < least]


def retemper(p, power):
    """Probabilities at temperature T, as they would be at temperature T / power."""
    if power == 1:
        return p
    q = p ** power
    return q / q.sum()


def evaluate_by(nets, which, host, observations, device, temp):
    """`evaluate`, observation i by nets[which[i]]."""
    result = [None] * len(observations)
    for n, net in enumerate(nets):
        at = [i for i, w in enumerate(which) if w == n]
        for i, r in zip(at, evaluate(net, host, [observations[i] for i in at], device, temp) if at else [], strict=True):
            result[i] = r
    return result


def choice_evidence(nets, host, past, teams, key, seed, device, why):
    """For each drawn opposing team the log probability of the orders that the opponent has given, had it been that team (scripts/netv2_evidence). `past`: [(saved root of an earlier request, the order
    that followed as `replies.order` reads it)]. The mean of the networks at temperature 1 with 5% uniform, as measured there. A request at which some team cannot be put counts for none."""
    from scripts.netv2_ledger.replies import key as read
    total = np.zeros(len(teams))
    batch = [{"id": f"past~{n}:{k}", "root": root, "seed": words(seed, 8, *key, n), "worldSeed": words(seed, 9, *key, n), "named": True, "look": True, "team": t} for n, (root, _) in enumerate(past) for k, t in enumerate(teams)]
    made = [w for b in range(0, len(batch), 512) for w in host.call("world", batch=batch[b:b + 512])]
    for b in range(0, len(made), 8 * len(teams)):
        part = made[b:b + 8 * len(teams)]
        rows = [part[j:j + len(teams)] for j in range(0, len(part), len(teams))]
        ok = [j for j, r in enumerate(rows) if all(w.get("sampled") and w.get("obs") for w in r)]
        why.update({"choices: earlier requests used": len(ok), "choices: earlier requests not usable": len(rows) - len(ok)})
        asked = [w for j in ok for w in rows[j]]
        if not asked:
            continue
        p = np.zeros(len(asked))
        for net in nets:
            for i, (w, (legal, q, _)) in enumerate(zip(asked, evaluate(net, host, [w["obs"] for w in asked], device, 1.0), strict=True)):
                keys = [read(w["names"][a]) for a in legal]
                want = past[int(w["id"][5:].split(":")[0])][1]
                p[i] += (.95 * sum(x for x, c in zip(q, keys, strict=True) if c == want) + .05 / len(set(keys))) / len(nets)
        total += np.log(p).reshape(len(ok), len(teams)).sum(0)
    return total


def playouts(net, host, jobs, *, worlds, depth, temp, device, seed, why=None, limit=768, real=False, log=None, finish=False, deadline=None, early=False, least=.5, know=None, first=None, later=None, other=None, past=None, trust=0.0, exact=False, kept=None, mirror=None, deduce=False):
    """jobs: root id -> (focal seat, [(action, prior)], rng key, turn). Returns root id -> {action: array [valid worlds, depth]} of the
    focal player's win probability after 1..depth turns. A switch that the world forbids (a trap) is scored through what the network then does, as in a
    real battle. `deadline` (time.monotonic()): stop there, every unfinished root is None. `real`: every world is the true battle (to judge a choice, never to make one).
    `first`, `later`: temperature of the simulated opponent in its first reply, and after that (`temp` if None).
    `other`: a second network; in every odd world it plays the opponent (its critic is never used). A list of n networks: world k is played against net if k % (n + 1) is 0, else against number k % (n + 1).
    `mirror`: this network plays the opponent in the worlds where `net` would (scripts/netv2_twin); our side and every value stay with `net`.
    `kept`: filled with root id -> the numbers of the worlds that count, in the order of the rows returned.
    `know` ('seen', 'items', 'moves' or 'all'): the worlds hold the opponent's real sets, for the Pokemon already seen (or only their items and abilities, or only their moves) or for all (evaluation only, never to play).
    `past` (root id -> what `choice_evidence` takes) with `trust` > 0: a world counts in proportion to exp(trust x evidence of its team); the rows returned are scaled so that their plain mean is the weighted one.
    `exact`: the unseen rest of the opposing team is drawn by Showdown's own generator around the seen Pokemon (complete.js).
    `deduce`: the sets of the opposing Pokemon that have been seen are drawn by what the battle has shown of them (scripts/netv2_deduce).
    `log` (a dict) gets for every root {action: [worlds whose battle really ended, worlds that refused the first choice]}.
    `early`: at the deadline the only group of roots is scored after all: each world counts the turns that all its candidates have reached, and the last of them also for the turns that are missing.
    `finish`: only worlds in which every candidate's battle really ended count. A world counts only if every candidate could be played in it; None if fewer than `least` of the worlds do. `why` counts what failed."""
    why = Counter() if why is None else why
    first, later = first or temp, later or temp
    nets = [net] if other is None else [net, *other] if isinstance(other, (list, tuple)) else [net, other]
    n_foes = len(nets)
    nets += [mirror] if mirror is not None else []
    foe = lambda k: int(k) % n_foes or (n_foes if mirror is not None else 0)  # noqa: E731 - which network plays the opponent in world k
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
                                          "worldSeed": words(seed, 5, *jobs[r][2], k), **({"real": True, "focal": jobs[r][0]} if real else {}), **({"know": know} if know else {}), **({"team": True} if trust and past[r] else {}), **({"exact": True} if exact else {}), **({"deduce": True} if deduce else {})} for r in group for k in range(worlds)])
        why.update("in Showdown: " + w["refused"][:80] for w in made if w.get("refused"))
        why["exact: not possible, drawn as before"] += sum(bool(w.get("spliced")) for w in made)
        why.update("untold: " + x for w in made for x in w.get("untold", ()))
        for x in (x for w in made for x in w.get("told", ())):  # know="moves": living Pokemon whose moves were given, and how many of these had not been shown
            why["told: Pokemon"] += 1
            why["told: Pokemon with a hidden move"] += x > 0
            why["told: hidden moves"] += x
        why.update("world: " + (w.get("error") or w.get("reason"))[:90] for w in made if not w.get("sampled"))
        made = [w for w in made if w.get("sampled")]
        forks = []
        if made:
            asked = [w for w in made if w["obs"]]  # nobody asks the opponent when only we replace a fainted Pokemon
            views = {w["id"]: ev for w, ev in zip(asked, evaluate_by(nets, [foe(w["id"].rsplit("@", 1)[1]) for w in asked], host, [w["obs"] for w in asked], device, temp), strict=True)}
            for w in made:
                r, k = w["id"].rsplit("@", 1)
                focal, menu, key, _ = jobs[r]
                reply = []
                if w["id"] in views:
                    legal, p, _ = views[w["id"]]
                    p = retemper(p, temp / first)
                    reply = [{"side": 1 - focal, "action": int(rng(seed, 6, *key, int(k)).choice(legal, p=p))}]
                forks += [{"id": f"{w['id']}:{x}", "root": w["id"], "seed": words(seed, 3, *key, int(k)),
                           "choices": sorted([{"side": focal, "action": x}, *reply], key=lambda c: c["side"])} for x, _ in menu]
        weight = {}
        for r in group if trust else ():
            mine = [w for w in made if w.get("team") and w["id"].rsplit("@", 1)[0] == r]
            if mine:
                e = trust * choice_evidence(nets, host, past[r], [w["team"] for w in mine], jobs[r][2], seed, device, why)
                weight.update(zip((w["id"] for w in mine), e, strict=True))
        split = lambda i: (*i.rsplit(":", 1)[0].rsplit("@", 1), int(i.rsplit(":", 1)[1]))  # noqa: E731
        trail, bad, step = {f["id"]: [] for f in forks}, set(), 0
        last = {}  # the turn of each fork's latest counted position: after a rejected choice both players can be asked again in the same turn
        states = host.call("fork", batch=forks) if forks else []
        if states:
            host.call("forget", batch=[{"id": w["id"], "root": w["id"]} for w in made])
        while states:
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
                elif s.get("terminal") is False:
                    bad.add((r, k))
                    why["cut off: rounds"] += 1
                elif "terminal" in s:
                    z = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[focal])
                    trail[s["id"]] += [z] * (depth - len(trail[s["id"]]))
                else:
                    live.append(s)
            # an early answer waits until every world has a scored turn (at most six rounds, and no new one after 10 s): those without one would be left out, and they are not a random part (Codex R67)
            waits = early and not finish and len(groups) == 1 and step < 6 and (deadline is None or time.monotonic() < deadline + 10) and any(not trail[s["id"]] and split(s["id"])[:2] not in bad for s in live)
            if deadline is not None and live and time.monotonic() > deadline and not waits:
                host.call("drop", batch=[{"id": s["id"]} for s in live])
                if not early or finish or len(groups) > 1:
                    return {**out, **{r: None for r in jobs if r not in out}}
                why["cut short"] += 1
                common = {}  # a fork falls behind when somebody faints, and its last value does not know that yet: all candidates of a world are compared over the turns that each of them has
                for i, t in trail.items():
                    w = split(i)[:2]
                    common[w] = min(common.get(w, depth), len(t))
                why["cut short: worlds without a scored turn"] += sum(h == 0 and w not in bad for w, h in common.items())
                for i, t in trail.items():
                    h = common[split(i)[:2]]
                    t[:] = t[:h] + t[:h][-1:] * (depth - h)
                break
            flat = [(s, d["side"], d["obs"]) for s in live for d in s["decisions"]]
            go, drop = {}, []
            if flat:
                for (s, side, _), (legal, p, v) in zip(flat, evaluate_by(nets, [0 if d == jobs[split(s["id"])[0]][0] else foe(split(s["id"])[1]) for s, d, _ in flat], host, [o for *_, o in flat], device, temp), strict=True):
                    r, k, _ = split(s["id"])
                    focal, _, key, _ = jobs[r]
                    if s["joint"] and side == focal and s["turn"] > last.get(s["id"], turns[r]):
                        last[s["id"]] = s["turn"]
                        trail[s["id"]].append(v)
                    x = int(rng(seed, 4, *key, int(k), step, side).choice(legal, p=p if side == focal else retemper(p, temp / later)))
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
            if kept is not None:
                kept[r] = good
            scale = np.array([weight.get(f"{r}@{k}", 0.0) for k in good])[:, None]
            if len(good):
                scale = np.exp(scale - scale.max())
                scale = scale / scale.mean()
                why.update({"choices: roots weighted": bool(trust and past[r]), "choices: sum of effective shares (%)": round(100 * float(1 / (scale ** 2).mean())) if trust and past[r] else 0})
            out[r] = {x: scale * np.array([trail[f"{r}@{k}:{x}"] for k in good]) for x, _ in menu} if len(good) >= least * worlds else None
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
    ap.add_argument("--counter", action="store_true", help="also search the favourite move's other version, with or without Terastallizing, when it is below --min-prob (scripts/netv2_counter)")
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--first", type=float, default=0.5, help="temperature of the simulated opponent in its first reply")
    ap.add_argument("--later", type=float, default=0.5, help="and after that")
    ap.add_argument("--foe-depth", type=int, default=0, help="the opponent searches too: so many turns (the last one counts), --foe-worlds worlds; 0: the raw network")
    ap.add_argument("--foe-worlds", type=int, default=32)
    ap.add_argument("--foe-net", type=Path, help="the opponent's network (default: --net)")
    ap.add_argument("--other", type=Path, help="a second network: it plays the simulated opponent in every odd world")
    ap.add_argument("--mirror", type=Path, help="this network plays the simulated opponent in the worlds where our own would (netv2_twin)")
    ap.add_argument("--know", choices=("seen", "items", "moves"), help="CHEATS, to measure a ceiling: our search (not the opponent's) is told the real sets of the Pokemon it has seen, or their items and abilities, or their moves")
    ap.add_argument("--trust", type=float, default=0.0, help="weigh the drawn teams by how well they explain the opponent's past orders, to this power (scripts/netv2_evidence)")
    ap.add_argument("--exact", action="store_true", help="draw the unseen Pokemon of the opponent by Showdown's own team generator")
    ap.add_argument("--deduce", action="store_true", help="draw the sets of the seen opposing Pokemon by what the battle has shown of them: missing effects, choice items, move order, damage (scripts/netv2_deduce)")
    ap.add_argument("--streams", type=Path, help="write what the searching player saw, in the form of recorded arena games (for replies.py)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from scripts.netv2_ledger.replies import order  # it imports this file
    net = load(a.net, a.device).eval()
    foe_net, other, mirror = (load(x, a.device).eval() if x else y for x, y in ((a.foe_net, net), (a.other, None), (a.mirror, None)))
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, any(getattr(x, "own_tera_visible", False) for x in (net, mirror)), a.fast)

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "sha": hashlib.sha256(a.net.read_bytes()).hexdigest(),
              **{f"{k}_sha": hashlib.sha256(x.read_bytes()).hexdigest() for k, x in (("foe_net", a.foe_net), ("other", a.other), ("mirror", a.mirror)) if x}})
        errors, void, why = 0, [0, 0], Counter()
        for start in range(0, a.pairs, a.batch):
            ids = [(p, seat) for p in range(start, min(a.pairs, start + a.batch)) for seat in (0, 1)]
            focal = {f"{p}:{s}": s for p, s in ids}
            gens = {f"{p}:{s}": rng(a.seed, 1, p, s) for p, s in ids}
            stats = {i: [0, 0] for i in focal}
            states = host.call("new", batch=[{"id": f"{p}:{s}", "seed": words(a.seed, 0, p, 3 + s),
                                              "teamSeeds": [words(a.seed, 0, p, 1), words(a.seed, 0, p, 2)]} for p, s in ids])
            step, saw, asked = 0, {i: [[], []] for i in focal}, {i: [] for i in focal}  # asked: (saved root, length of our stream, turn) of the first move request of every earlier turn
            while states:
                for s in states:
                    if "error" in s:
                        errors += 1
                        emit({"kind": "error", **s})
                    elif "terminal" in s:
                        errors += not s["terminal"]  # cut off by the host
                        z = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[focal[s["id"]]])
                        emit({"kind": "game", "id": s["id"], "turn": s["turn"], "score": z, "searched": stats[s["id"]][0], "changed": stats[s["id"]][1]})
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen, jobs, foes, alone = {}, {}, {}, set()  # alone: searched only because of --counter
                for (s, side, _), (legal, p, v) in zip(flat, evaluate_by([net, foe_net], [int(d != focal[s["id"]]) for s, d, _ in flat], host, [o for *_, o in flat], a.device, a.temperature), strict=True):
                    i = s["id"]
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= a.min_prob]
                    extra = counterpart(legal, p, a.min_prob) if a.counter and side == focal[i] and s["joint"] else []
                    if side == focal[i] and len(menu) + len(extra) >= 2 and (s["joint"] or (a.replace and max(legal) < 6)):
                        alone.update([i] * (len(menu) == 1))
                        jobs[i] = (side, menu + extra, (*map(int, i.split(":")), step), s["turn"] + (not s["joint"]))  # a replacement first completes its own turn
                        s["value"] = v
                    theirs = [(int(x), float(q)) for x, q in zip(legal, p) if q >= .01]  # the opponent is the same in every arm: --min-prob and --tau are only ours
                    if a.foe_depth and side != focal[i] and len(theirs) >= 2 and s["joint"]:
                        foes[f"{i}~foe"] = (side, theirs, (*map(int, i.split(":")), step, 1), s["turn"])
                if a.streams or a.trust:
                    for r in host.call("stream", batch=[{"id": s["id"], "focal": focal[s["id"]]} for s in states if s["joint"]]):
                        saw[r["id"]] = [r["stream"], [*saw[r["id"]][1], len(r["stream"])]]
                past = {i: [(root, o) for root, n, _ in asked[i] if (o := order([x for m in saw[i][0][n:] for x in m.split("\n")], 1 - focal[i])) is not None] for i in jobs} if a.trust else None
                if a.trust and (now := [s["id"] for s in states if s["joint"] and (not asked[s["id"]] or asked[s["id"]][-1][2] < s["turn"])]):  # a trapped player is asked twice in a turn: one order, counted once
                    host.call("isave", batch=[{"id": i, "root": f"{i}!{step}", "focal": focal[i]} for i in now])
                    turn = {s["id"]: s["turn"] for s in states}
                    for i in now:
                        asked[i].append((f"{i}!{step}", len(saw[i][0]), turn[i]))
                host.call("isave", batch=[{"id": i, "root": i, "focal": focal[i]} for i in jobs])
                found = playouts(net, host, jobs, worlds=a.worlds, depth=a.depth, temp=a.temperature, device=a.device, seed=a.seed, why=why, first=a.first, later=a.later, other=other, mirror=mirror, know=a.know, past=past, trust=a.trust, exact=a.exact, deduce=a.deduce)
                host.call("forget", batch=[{"id": i, "root": i} for i in jobs])
                if foes:
                    host.call("isave", batch=[{"id": r.split("~")[0], "root": r, "focal": j[0]} for r, j in foes.items()])
                    theirs = playouts(foe_net, host, foes, worlds=a.foe_worlds, depth=a.foe_depth, temp=a.temperature, device=a.device, seed=a.seed, why=why)
                    host.call("forget", batch=[{"id": r, "root": r} for r in foes])
                    for r, (seat, menu, _, turn) in foes.items():
                        if theirs[r] is not None:
                            score = {x: float(theirs[r][x][:, -1].mean()) + .01 * np.log(p) for x, p in menu}
                            best = max(score, key=score.get)
                            emit({"kind": "foe", "id": r.split("~")[0], "turn": turn, "p": round(dict(menu)[best], 4)})
                            chosen[r.split("~")[0]][seat] = best
                for s in states:
                    i = s["id"]
                    if i not in jobs:
                        continue
                    if found[i] is None:
                        void[not s["joint"]] += 1  # after a pivot move the importer cannot rebuild the battle: the raw network chooses
                        continue
                    seat, menu, _, _ = jobs[i]
                    score = {x: float((found[i][x].mean() if a.mean else found[i][x][:, -1].mean()) + a.tau * np.log(max(p, 1e-12))) for x, p in menu}
                    best, old = max(score, key=score.get), chosen[i][seat]
                    if i in alone and best == menu[0][0]:
                        best = old  # nothing beat the only move above the cut: what was chosen without a search stands
                    stats[i][0] += 1
                    stats[i][1] += best != old
                    emit({"kind": "root", "id": i, "replace": not s["joint"], "turn": s["turn"], "v": round(s["value"], 4), "worlds": len(found[i][menu[0][0]]), "old": old, "best": best,
                          "prior": {x: round(p, 4) for x, p in menu}, "q": {x: found[i][x].mean(0).round(4).tolist() for x, _ in menu}})
                    chosen[i][seat] = best
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
            if a.trust:
                host.call("forget", batch=[{"id": r, "root": r} for x in asked.values() for r, *_ in x])
            for i, (stream, at) in saw.items() if a.streams else ():
                log = []
                for n, m in enumerate(stream):
                    log += [[0, f"ANSWER |{n}"]] * (n in at) + [[0, ">battle\n" + m]]
                with gzip.open(a.streams / f"{a.seed}-{i.replace(':', '-')}.json.gz", "wt") as f:
                    json.dump(log, f)
        emit({"kind": "end", "errors": errors, "void_roots": void[0], "void_switches": void[1], "why": dict(why.most_common())})
        proc.stdin.close()


if __name__ == "__main__":
    main()
