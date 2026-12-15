"""Honest one-turn search values for every plausible move, at joint decisions of raw self-play (both seats), for distillation.

The games are never changed by the search: both sides play the raw network at temperature 0.5. Each joint decision of each
side is searched from that side's own information exactly as in honest.py (worlds from the set library and generator,
replies from its own opponent-action head, 16 worlds, the same worlds, replies and dice for every move). Saved per root:
the observation, the policy at temperature 1, the critic value, the menu and each move's mean one-turn value.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.honest import SEATS, evaluate
from scripts.netv2_ledger.ledger import Host, rng, words

MENU = 6


def stream(a, n):
    """Random stream n of the search (worlds, replies, dice, continuations). Salt 0 is the original labelling; another salt
    redraws all of them while the games (streams 0 and 1) stay the same."""
    return n if a.salt == 0 else 1000 * a.salt + n


def search(net, host, a, roots, step):
    """roots: list of (id, side, ev). Returns {(id, side): {action: mean value}} for complete menus."""
    forks, menus = [], {}
    for i, side, ev in roots:
        legal, p, _, opp = ev
        menu = [int(x) for x, q in sorted(zip(legal, p), key=lambda t: -t[1]) if q >= a.min_prob][:MENU]
        if len(menu) < 2:
            continue
        r = f"{i}~{side}"
        menus[r] = (i, side, menu)
        host.call("save", batch=[{"id": i, "root": r}])
        key = [*map(int, i.split(":")), side, step]
        for k in range(a.universes):
            common = {"root": r, "focal": side, "probs": opp, "resample": True, "seed": words(a.seed, stream(a, 3), *key, k),
                      "worldSeed": words(a.seed, stream(a, 5), *key, k), "replySeed": words(a.seed, stream(a, 6), *key, k)}
            forks += [{"id": f"{r}:{x}:{k}", "action": x, **common} for x in menu]
    values, errors, bad = {}, 0, set()
    for b in range(0, len(forks), 512):
        part = forks[b:b + 512]
        # continuation draws keyed by game, side, decision and world, shared by the sibling moves
        fgen = {}
        for f in part:
            r, x, k = f["id"].rsplit(":", 2)
            g = int(r.split(":")[0])
            fgen[f["id"]] = rng(a.seed, stream(a, 4), g, menus[r][1], step, int(k))
        kids = host.call("hfork", batch=part)
        for c in kids:
            if c.get("sampled") is False:
                bad.add(c["id"])
                a.counts["unsampled"] += 1
            if c.get("rejected"):
                bad.add(c["id"])
                a.counts["rejected"] += 1
        while kids:
            live = []
            for c in kids:
                side = menus[c["id"].rsplit(":", 2)[0]][1]
                if "error" in c:
                    errors += 1
                    a.counts["error"] += 1
                elif "terminal" in c:
                    values[c["id"]] = .5 if not c["terminal"] or c["winner"] not in SEATS else float(c["winner"] == SEATS[side])
                else:
                    live.append(c)
            if not live:
                break
            kev = evaluate(net, host, [c["decisions"][0]["obs"] for c in live], a.device, 0.5)
            done, go = [], []
            for c, ev in zip(live, kev, strict=True):
                if c["joint"]:
                    values[c["id"]] = ev[2]
                    done.append({"id": c["id"]})
                else:
                    go.append({"id": c["id"], "choices": [{"side": c["decisions"][0]["side"], "action": int(fgen[c["id"]].choice(ev[0], p=ev[1]))}]})
            if done:
                host.call("drop", batch=done)
            kids = host.call("step", batch=go) if go else []
    out = {}
    for r, (i, side, menu) in menus.items():
        host.call("forget", batch=[{"id": i, "root": r}])
        q = {x: [None if f"{r}:{x}:{k}" in bad else values.get(f"{r}:{x}:{k}") for k in range(a.universes)] for x in menu}
        if all(None not in v for v in q.values()):
            out[(i, side)] = {x: float(np.mean(v)) for x, v in q.items()}
        else:
            a.counts["dropped_roots"] += 1
    return out, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--universes", type=int, default=16)
    ap.add_argument("--min-prob", type=float, default=0.01)
    ap.add_argument("--salt", type=int, default=0, help="redraw every search draw, same games (a label-noise check)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.counts = {"unsampled": 0, "rejected": 0, "error": 0, "dropped_roots": 0}
    net = load(a.net, a.device)
    net.eval()
    rows = {"obs": [], "prior": [], "value": [], "menu": [], "q": [], "game": [], "turn": [], "side": []}
    errors = 0
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = Host(proc, bool(getattr(net, "own_tera_visible", False)))
        for start in range(0, a.games, a.batch):
            ids = [f"{g}:0" for g in range(start, min(a.games, start + a.batch))]
            gens = {i: rng(a.seed, 1, int(i.split(":")[0])) for i in ids}
            states = host.call("new", batch=[{"id": i, "seed": words(a.seed, 0, int(i.split(":")[0]), 3),
                                              "teamSeeds": [words(a.seed, 0, int(i.split(":")[0]), 1), words(a.seed, 0, int(i.split(":")[0]), 2)]}
                                             for i in ids])
            step = 0
            while states:
                errors += sum("error" in s for s in states)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
                evs = evaluate(net, host, [o for *_, o in flat], a.device, 1.0, aux=True)
                joint = {s["id"] for s in states if s["joint"]}
                labels, e = search(net, host, a, [(i, side, ev) for (i, side, _), ev in zip(flat, evs) if i in joint], step)
                errors += e
                choices = {}
                for (i, side, obs), ev in zip(flat, evs, strict=True):
                    p2 = ev[1] ** 2
                    choices.setdefault(i, []).append({"side": side, "action": int(gens[i].choice(ev[0], p=p2 / p2.sum()))})
                    if (i, side) in labels:
                        q = labels[(i, side)]
                        prior = np.zeros(len(obs["action_mask"]), np.float32)
                        prior[ev[0]] = ev[1]
                        rows["obs"].append(obs)
                        rows["prior"].append(prior)
                        rows["value"].append(ev[2])
                        rows["menu"].append(np.array(list(q) + [-1] * (MENU - len(q)), np.int16))
                        rows["q"].append(np.array(list(q.values()) + [np.nan] * (MENU - len(q)), np.float32))
                        rows["game"].append(int(i.split(":")[0]))
                        rows["turn"].append(step)
                        rows["side"].append(side)
                states = host.call("step", batch=[{"id": i, "choices": c} for i, c in choices.items()])
                step += 1
            print(f"games {min(a.games, start + a.batch)} roots {len(rows['q'])} errors {errors} {a.counts}", flush=True)
        proc.stdin.close()
    arrays = {f"obs_{n}": np.asarray([o[n] for o in rows["obs"]], dtype=d).reshape(len(rows["obs"]), *s) for n, (d, s) in host.fields.items()}
    np.savez_compressed(a.out, **arrays, **{k: np.asarray(v) for k, v in rows.items() if k != "obs"}, errors=errors,
                        **{f"count_{k}": v for k, v in a.counts.items()})


if __name__ == "__main__":
    main()
