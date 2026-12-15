"""One exact turn of search for a player who may NOT cheat, against the raw network.

At each joint decision the focal side redraws the opponent's hidden information from what it has seen (the random-battle
set library for revealed Pokemon, the team generator for unseen ones), draws the opponent's reply from its own
opponent-action head, and scores each plausible own move by its own critic after one exact turn. The same worlds, replies
and dice serve every candidate. `--true-worlds` keeps the hidden teams true (a decomposition arm, not a legal player). `--minrep`: when a fork reaches an
opponent's forced switch, it is copied once per replacement and the fork is worth the worst copy for the focal side (by default
the replacement is drawn uniformly).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import batch_to_tensors, load
from porygon.v2.spec import v21_view
from scripts.netv2_ledger.ledger import Host, rng, words

SEATS = ("p1", "p2")


@torch.no_grad()
def evaluate(net, host, observations, device, temp, aux=False):
    arrays = {n: np.asarray([o[n] for o in observations], dtype=d).reshape(len(observations), *s)
              for n, (d, s) in host.fields.items()}
    if host.own_tera and not getattr(net, "own_tera_visible", False):
        arrays = v21_view(arrays)
    out = net(batch_to_tensors(arrays, device), aux=aux)
    logits = out["logits"].float().cpu().numpy().astype(np.float64)
    values = (out["value"].float().cpu().numpy().astype(np.float64).reshape(-1) + 1) / 2
    opp = torch.softmax(out["aux"]["opp_action"].float(), -1).cpu().numpy() if aux else [None] * len(values)
    result = []
    for row, mask, value, o in zip(logits, arrays["action_mask"], values, opp, strict=True):
        legal = np.flatnonzero(mask)
        w = np.exp((row[legal] - row[legal].max()) / temp)
        result.append((legal, w / w.sum(), float(value), None if o is None else [round(float(x), 6) for x in o]))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--universes", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--min-prob", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--true-worlds", action="store_true")
    ap.add_argument("--import", dest="imported", action="store_true", help="rebuild each fork from the focal player's stream only")
    ap.add_argument("--minrep", action="store_true", help="opponent replacements: the worst for us by our critic")
    ap.add_argument("--no-search", action="store_true", help="the focal side plays the raw network too (a control)")
    ap.add_argument("--item-fix", action="store_true", help="the focal side sees removed opponent items as removed (with --no-search only)")
    ap.add_argument("--dump", type=Path, help="save the focal side's observation at every joint decision, with the game's final score")
    ap.add_argument("--leaf-net", type=Path, help="score the search's leaves with this network's value head (default: --net)")
    ap.add_argument("--probe-net", type=Path, help="also score the same leaves with this critic and count the searched decisions it would change")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert a.no_search or not a.item_fix, "forks are built without the fix"
    assert not (a.probe_net and a.minrep), "the probe does not follow replacement copies"
    net = load(a.net, a.device)
    net.eval()
    leaf = load(a.leaf_net, a.device).eval() if a.leaf_net else net
    probe = load(a.probe_net, a.device).eval() if a.probe_net else None
    assert len({bool(getattr(n, "own_tera_visible", False)) for n in (net, leaf, probe) if n is not None}) == 1
    sha = {k: p and hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("net", a.net), ("leaf", a.leaf_net or a.net), ("probe", a.probe_net))}
    with a.out.open("x") as out, subprocess.Popen(
            [os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = Host(proc, bool(getattr(net, "own_tera_visible", False)))
        errors, true_worlds, forks_made, rejected_forks = 0, 0, 0, 0
        dump = {"obs": {n: [] for n in host.fields}, "z": [], "pair": [], "seat": [], "turn": []}
        pending = {}  # game id -> row indices waiting for its final score

        def emit(r):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)

        emit({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "sha": sha})
        for start in range(0, a.pairs, a.batch):
            focal, states = {}, []
            for p in range(start, min(a.pairs, start + a.batch)):
                for seat in (0, 1):
                    i = f"{p}:{seat}"
                    focal[i] = seat
                    states.append({"id": i, "seed": words(a.seed, 0, p, 3 + seat),
                                   "teamSeeds": [words(a.seed, 0, p, 1), words(a.seed, 0, p, 2)],
                                   **({"itemFix": True, "focal": seat} if a.item_fix else {})})
            gens = {i: rng(a.seed, 1, *map(int, i.split(":"))) for i in focal}
            # searched, changed, claimed, branched, min != mean choice, menu lost a candidate, decisions with a menu, probe would differ
            stats = {i: [0, 0, 0.0, 0, 0, 0, 0, 0] for i in focal}
            states, step = host.call("new", batch=states), 0
            while states:
                for s in states:
                    if "error" in s:
                        errors += 1
                        emit({"kind": "error", **s})
                    elif "terminal" in s:
                        seat = focal[s["id"]]
                        z = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[seat])
                        for r in pending.pop(s["id"], []):
                            dump["z"][r] = z
                        emit({"kind": "game", "id": s["id"], "turn": s["turn"], "score": z, "searched": stats[s["id"]][0],
                              "changed": stats[s["id"]][1], "claimed": round(stats[s["id"]][2], 4),
                              "branched": stats[s["id"]][3], "minflip": stats[s["id"]][4], "partial": stats[s["id"]][5],
                              "menued": stats[s["id"]][6], "probe_flips": stats[s["id"]][7]})
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
                evs = {}
                for (i, side, _), ev in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, a.temperature, aux=True), strict=True):
                    evs.setdefault(i, {})[side] = ev
                chosen = {i: {d: int(gens[i].choice(e[0], p=e[1])) for d, e in sorted(v.items())} for i, v in evs.items()}
                if a.dump:
                    for i, side, o in flat:
                        if side == focal[i] and next(s for s in states if s["id"] == i)["joint"]:
                            for n, (d, shape) in host.fields.items():
                                dump["obs"][n].append(np.asarray(o[n], dtype=d).reshape(shape))
                            pending.setdefault(i, []).append(len(dump["z"]))
                            dump["z"].append(np.nan)
                            dump["pair"].append(int(i.split(":")[0]))
                            dump["seat"].append(focal[i])
                            dump["turn"].append(step)
                forks, menus = [], {}
                for s in states:
                    i, seat = s["id"], focal[s["id"]]
                    if not s["joint"] or a.no_search:
                        continue
                    legal, p, _, opp = evs[i][seat]
                    menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= a.min_prob]
                    if len(menu) < 2:
                        continue
                    menus[i] = menu
                    host.call("isave" if a.imported else "save", batch=[{"id": i, "root": i, "focal": seat}])
                    key = [*map(int, i.split(":")), step]
                    for k in range(a.universes):
                        common = {"root": i, "focal": seat, "probs": opp, "resample": not a.true_worlds, "minrep": a.minrep,
                                  "seed": words(a.seed, 3, *key, k), "worldSeed": words(a.seed, 5, *key, k),
                                  "replySeed": words(a.seed, 6, *key, k)}
                        forks += [{"id": f"{i}:{x}:{k}", "action": x, **common} for x, _ in menu]
                values, tree, pvalues = {}, {}, {}
                for b in range(0, len(forks), 512):
                    part = forks[b:b + 512]
                    fgen = {f["id"]: rng(a.seed, 4, *map(int, f["id"].split(":")), step) for f in part}
                    kids = host.call("hfork", batch=part)
                    forks_made += len(part)
                    true_worlds += sum(1 for c in kids if c.get("sampled") is False)
                    # no value from a world that could not be drawn (it keeps placeholder or TRUE sets), nor from a fork whose
                    # focal action was rejected (a retry would be credited to the candidate)
                    unsampled = (a.imported or not a.true_worlds)
                    skip = {c["id"] for c in kids if (unsampled and c.get("sampled") is False) or c.get("rejected")}
                    rejected_forks += sum(1 for c in kids if c.get("rejected"))
                    if skip:
                        host.call("drop", batch=[{"id": c["id"]} for c in kids if c["id"] in skip and "decisions" in c])
                        kids = [c for c in kids if c["id"] not in skip]
                    while kids:
                        live, splits = [], []
                        for c in kids:
                            seat = focal[c["id"].rsplit(":", 2)[0]]
                            if "error" in c:
                                errors += 1
                                if errors <= 20:
                                    emit({"kind": "fork_error", **c})
                            elif "terminal" in c:
                                values[c["id"]] = .5 if not c["terminal"] or c["winner"] not in SEATS else float(c["winner"] == SEATS[seat])
                            elif "branch" in c:
                                splits.append(c)
                            else:
                                live.append(c)
                        nxt = []
                        if splits:
                            items = []
                            for c in splits:
                                tree[c["id"]] = [f"{c['id']}/{j}" for j in range(len(c["branch"]))]
                                for kid, r in zip(tree[c["id"]], c["branch"]):
                                    fgen[kid] = copy.deepcopy(fgen[c["id"]])
                                    items.append({"id": kid, "root": c["id"], "replacement": r})
                            nxt += host.call("branch", batch=items)
                            host.call("drop", batch=[{"id": c["id"]} for c in splits])
                        if not live:
                            kids = nxt
                            continue
                        # leaves by the leaf critic, our forced switches by the playing network
                        leaves, inner = [c for c in live if c["joint"]], [c for c in live if not c["joint"]]
                        done, go = [], []
                        if leaves:
                            for c, ev in zip(leaves, evaluate(leaf, host, [c["decisions"][0]["obs"] for c in leaves], a.device, a.temperature), strict=True):
                                values[c["id"]] = ev[2]
                                done.append(c["id"])
                            if probe is not None:
                                for c, ev in zip(leaves, evaluate(probe, host, [c["decisions"][0]["obs"] for c in leaves], a.device, a.temperature), strict=True):
                                    pvalues[c["id"]] = ev[2]
                        if inner:
                            for c, ev in zip(inner, evaluate(net, host, [c["decisions"][0]["obs"] for c in inner], a.device, a.temperature), strict=True):
                                go.append({"id": c["id"], "choices": [{"side": c["decisions"][0]["side"],
                                                                       "action": int(fgen[c["id"]].choice(ev[0], p=ev[1]))}]})
                        if done:
                            host.call("drop", batch=[{"id": c} for c in done])
                        kids = nxt + (host.call("step", batch=go) if go else [])
                def worth(n, agg):  # a leaf's value, or the aggregate of its replacement copies; None if any copy failed
                    if n in values:
                        return values[n]
                    if n not in tree:
                        return None
                    v = [worth(c, agg) for c in tree[n]]
                    return None if any(x is None for x in v) else agg(v)

                for i, menu in menus.items():
                    host.call("forget", batch=[{"id": i, "root": i}])
                    q, qmean, split = {}, {}, False
                    for x, prior in menu:
                        ids = [f"{i}:{x}:{k}" for k in range(a.universes)]
                        v = [worth(n, min) for n in ids]
                        if all(y is not None for y in v):
                            q[x] = (float(np.mean(v)), prior)
                            qmean[x] = (float(np.mean([worth(n, np.mean) for n in ids])), prior)
                            split = split or any(n in tree for n in ids)
                    stats[i][5] += len(q) < len(menu)
                    stats[i][6] += 1
                    if len(q) < 2:
                        continue
                    seat = focal[i]
                    best = max(q, key=lambda x: q[x][0] + a.tau * np.log(q[x][1]))
                    stats[i][3] += split
                    stats[i][4] += best != max(qmean, key=lambda x: qmean[x][0] + a.tau * np.log(qmean[x][1]))
                    old = chosen[i][seat]
                    if probe is not None:  # same forks, same terminal scores, the other critic at the leaves
                        qp = {x: float(np.mean([pvalues.get(f"{i}:{x}:{k}", values[f"{i}:{x}:{k}"]) for k in range(a.universes)])) for x in q}
                        stats[i][7] += best != max(qp, key=lambda x: qp[x] + a.tau * np.log(q[x][1]))
                    stats[i][0] += 1
                    stats[i][1] += best != old
                    if old in q:
                        stats[i][2] += q[best][0] - q[old][0]
                    chosen[i][seat] = best
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]}
                                                  for i, c in chosen.items()])
                step += 1
        emit({"kind": "end", "errors": errors, "forks": forks_made, "unsampled_worlds": true_worlds, "rejected_forks": rejected_forks})
        if a.dump:  # rows of games that ended in an error keep z = nan and are left out by the fitter
            np.savez_compressed(a.dump, **{f"obs_{n}": np.stack(v) for n, v in dump["obs"].items()},
                                **{k: np.asarray(v) for k, v in dump.items() if k != "obs"})
        proc.stdin.close()


if __name__ == "__main__":
    main()
