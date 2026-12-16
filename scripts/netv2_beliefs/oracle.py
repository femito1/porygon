"""Can our network use better knowledge of the opponent's sets? (PREREG.md) The decisions of the finished pilot (scripts/netv2_terminal) are reached again by the same seeds; the raw network answers
once from its usual observation and once from one in which the guesses about the sets of the seen Pokemon are replaced by the truth. The pilot holds the true value of every move.
python -m scripts.netv2_beliefs.oracle --net NET --pilot DIR --shard K --device cuda --out FILE;   python -m scripts.netv2_beliefs.oracle --score DIR_OF_OUT --pilot DIR"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

SEED, GAMES, RATE = 8301000, 25, .15


def make(a):
    from porygon.v2.model import load
    from scripts.netv2_ledger.deep import PackedHost, evaluate
    from scripts.netv2_ledger.ledger import rng, words
    net, seed = load(a.net, a.device).eval(), SEED + a.shard
    known = {(x["id"], x["turn"]): x["prior"] for x in map(json.loads, (a.pilot / "done" / f"{a.shard}.jsonl").open()) if x["kind"] == "root"}
    with a.out.open("x") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        n = off = errors = 0
        for start in range(0, GAMES, 8):
            ids = range(start, min(GAMES, start + 8))
            gens = {str(g): rng(seed, 1, g, 0) for g in ids}
            states, step = host.call("new", batch=[{"id": str(g), "seed": words(seed, 0, g, 3), "teamSeeds": [words(seed, 0, g, 1), words(seed, 0, g, 2)]} for g in ids]), 0
            while states:
                errors += sum("error" in s for s in states)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen, jobs = {}, []
                for (s, side, obs), (legal, p, v) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, .5), strict=True):
                    i = s["id"]
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    if s["joint"] and side == int(i) % 2 and (i, s["turn"]) in known:
                        old = known[i, s["turn"]]
                        mine = {str(x): float(q) for x, q in zip(legal, p) if q >= .01}
                        if set(mine) != set(old) or max(abs(mine[x] - old[x]) for x in old) > .01:
                            off += 1  # the game has left the pilot's path
                            continue
                        jobs.append((i, side, s["turn"], obs, legal, p, v))
                if jobs:
                    told = host.call("oracle", batch=[{"id": i, "focal": side} for i, side, *_ in jobs])
                    assert all(t["same"] == j[3] for t, j in zip(told, jobs, strict=True)), "the observation changed"
                    for t, (i, _, turn, _, legal, p, v), (legal2, p2, v2) in zip(told, jobs, evaluate(net, host, [t["obs"] for t in told], a.device, .5), strict=True):
                        assert list(legal) == list(legal2)
                        n += 1
                        print(json.dumps({"id": i, "turn": turn, "p": dict(zip(map(str, legal), p.round(6).tolist())), "told": dict(zip(map(str, legal), p2.round(6).tolist())), "unclean": t["unclean"], "v": float(v), "v_told": float(v2)}), file=out, flush=True)
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
        print(json.dumps({"end": True, "roots": n, "known": len(known), "off_path": off, "errors": errors}), file=out, flush=True)
        proc.stdin.close()


def score(a):
    rows, games, marks, info = [], {}, {}, {"shards": 0, "roots": 0, "known": 0, "off_path": 0}
    for f in sorted(a.score.glob("*.jsonl"), key=lambda f: int(f.stem)):
        r = [json.loads(x) for x in f.open()]
        assert r[-1].get("end") and not r[-1]["errors"], f
        info = {k: v + (1 if k == "shards" else r[-1][k]) for k, v in info.items()}
        pilot = [json.loads(x) for x in (a.pilot / "done" / f.name).open()]
        games.update({(f.stem, x["id"]): len(games) + j for j, x in enumerate(y for y in pilot if y["kind"] == "game")})
        truth = {(x["id"], x["turn"]): x for x in pilot if x["kind"] == "root"}
        for x in r[:-1]:
            for c in x.get("unclean", ()):
                marks[c] = marks.get(c, 0) + 1
            t = truth[x["id"], x["turn"]]["truth"]
            m = list(t)
            real = np.array([np.mean(t[k]) / 2 for k in m])
            p, q = (np.array([x[c][k] for k in m]) for c in ("p", "told"))
            out = 1 - q.sum()
            p = p / p.sum()
            now = p @ real
            # a move outside the stored menu has no known value: it counts as the network's present average, so for nothing
            rows.append((games[f.stem, x["id"]], q @ (real - now), real.max() - p @ real, .5 * (np.abs(q - p).sum() + out), out, (x["v"] - p @ real) ** 2, (x["v_told"] - p @ real) ** 2, not x.get("unclean"), 100 * out))
    z, n = np.array(rows), len(games)
    print(info, n, "games")
    g = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000)
    inside = z[:, 4] < .05
    clean = z[:, 7] > 0
    print("decisions that are not clean:", marks, f"{100 * (~clean).mean():.1f}%")
    for name, d in (("told the real sets", z[:, 1]), ("  clean decisions (others 0)", z[:, 1] * clean), ("  clean, scaled to all", z[:, 1] * clean / clean.mean()), ("  only where the menu fits", z[:, 1] * inside), ("the best move by the truth", z[:, 2])):
        total = 100 * np.bincount(z[:, 0].astype(int), weights=d, minlength=n) / RATE
        lo, hi = np.quantile(g @ total / n, [.025, .975])
        print(f"{name:28s} {total.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}] points per 100 games over the network as it is")
    print(f"policy moved by {100 * z[:, 3].mean():.1f}%; mass on moves outside the stored menu {100 * z[:, 4].mean():.2f}%, over 5% in {100 * (~inside).mean():.1f}% of the decisions; critic's squared error against the true value {z[:, 5].mean():.4f} -> {z[:, 6].mean():.4f}")


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--shard", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--score", type=Path)
    return ap.parse_args()


if __name__ == "__main__":
    args = arguments()
    score(args) if args.score else make(args)
