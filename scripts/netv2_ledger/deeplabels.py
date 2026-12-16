"""Labels for training: the playout search (deep.py, Rust simulator) at the decisions of raw self-play, both seats, each from its own information.
The games go on with the raw network at temperature 0.5 and are never changed by the search. Per root: the packed observation, the policy at temperature
1, the critic, the menu, each move's mean win probability after 1..depth turns (both halves of the worlds apart), and the result of the game."""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, evaluate, playouts
from scripts.netv2_ledger.honest import SEATS
from scripts.netv2_ledger.ledger import rng, words

MENU = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--min-prob", type=float, default=0.01, help="of the temperature-0.5 policy, as in the search that plays")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int, default=4096)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net = load(a.net, a.device).eval()
    rows = {k: [] for k in ("obs", "prior", "value", "menu", "q", "game", "turn", "side", "worlds")}
    result, why, errors, void = {}, Counter(), 0, 0
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        for start in range(0, a.games, a.batch):
            ids = range(start, min(a.games, start + a.batch))
            gens = {str(g): rng(a.seed, 1, g) for g in ids}
            states = host.call("new", batch=[{"id": str(g), "seed": words(a.seed, 0, g, 3), "teamSeeds": [words(a.seed, 0, g, 1), words(a.seed, 0, g, 2)]} for g in ids])
            step = 0
            while states:
                for s in states:
                    errors += "error" in s
                    if "terminal" in s:
                        result[int(s["id"])] = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[0])
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen, jobs, seen = {}, {}, {}
                for (s, side, obs), (legal, p1, v) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, 1.0), strict=True):
                    i = s["id"]
                    p = p1 ** 2 / (p1 ** 2).sum()  # temperature 0.5
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    menu = sorted(((int(x), float(q)) for x, q in zip(legal, p) if q >= a.min_prob), key=lambda t: -t[1])[:MENU]
                    if s["joint"] and len(menu) >= 2:
                        r = f"{i}~{side}"
                        jobs[r] = (side, menu, (int(i), side, step), s["turn"])
                        seen[r] = (obs, legal, p1, v)
                host.call("isave", batch=[{"id": r.split("~")[0], "root": r, "focal": j[0]} for r, j in jobs.items()])
                found = playouts(net, host, jobs, worlds=a.worlds, depth=a.depth, temp=.5, device=a.device, seed=a.seed, why=why, limit=a.limit)
                host.call("forget", batch=[{"id": r, "root": r} for r in jobs])
                for r, (side, menu, (g, _, _), turn) in jobs.items():
                    if found[r] is None:
                        void += 1
                        continue
                    obs, legal, p1, v = seen[r]
                    prior = np.zeros(host.row["action_mask"].shape[0], np.float32)
                    prior[legal] = p1
                    q = np.full((MENU, 2, a.depth), np.nan, np.float32)
                    for m, (x, _) in enumerate(menu):
                        q[m] = [found[r][x][h::2].mean(0) for h in (0, 1)]
                    for k, z in (("obs", np.frombuffer(base64.b64decode(obs), np.uint8)), ("prior", prior), ("value", v), ("menu", [x for x, _ in menu] + [-1] * (MENU - len(menu))),
                                 ("q", q), ("game", g), ("turn", turn), ("side", side), ("worlds", len(found[r][menu[0][0]]))):
                        rows[k].append(z)
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
            print(f"games {ids[-1] + 1} roots {len(rows['q'])} void {void} errors {errors} {dict(why.most_common(4))}", flush=True)
        proc.stdin.close()
    assert errors == 0 and len(result) == a.games, "a game was lost"
    win = np.array([result[g] if s == 0 else 1 - result[g] for g, s in zip(rows["game"], rows["side"], strict=True)], np.float32)
    with a.out.open("wb") as f:
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in rows.items()}, win=win, fields=json.dumps(host.row.descr), void=void, seed=a.seed, depth=a.depth, worlds_asked=a.worlds)


if __name__ == "__main__":
    main()
