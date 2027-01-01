"""Does the battle's own evidence tell us more about the opponent's sets? (PREREG.md) Ordinary sampled play of two networks (temperature 0.5); at every joint decision the living opposing Pokemon that our side has seen are
graded: the chance of the real four moves in the draw as it is (p) and with DEDUCE (q). One line for each game, sums only.
python -m scripts.netv2_deduce.measure --net SIGHT --foe NET --seed S --games N --device cuda --out FILE;   python -m scripts.netv2_deduce.measure --score DIR"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

FLOOR = 1e-6
SUMS = ("n", "p", "q", "active_n", "active_p", "active_q", "one_p", "one_q", "right_p", "right_q", "item_p", "item_q", "changed", "affected", "excluded", "unclear")


def loss(x):
    return -math.log(max(FLOOR, x))


def add(total, rows):
    """Add the graded Pokemon of one decision to a game's sums."""
    for x in rows:
        if x.get("lost"):
            total["lost"] += 1
            continue
        p, q = loss(x["p"]), loss(x["q"])
        for k, v in (("n", 1), ("p", p), ("q", q), ("one_p", x["one"][0]), ("one_q", x["one"][1]), ("right_p", x["p"]), ("right_q", x["q"]), ("item_p", x["item"][0]), ("item_q", x["item"][1]), ("changed", x["changed"])):
            total[k] += v
        if x["active"]:
            total["active_n"] += 1
            total["active_p"] += p
            total["active_q"] += q
        if x["changed"] and x["supported"]:  # the draw differs and could draw the real moves before
            total["affected"] += 1
            total["excluded"] += bool(x["wrong"])
            total["real moves gone"] += not x.get("left", True)  # asked for by Codex astra on 2027-01-01: looks at the filtered sets themselves, not at the rules that made them
            total["excluded in a team with a disguise"] += bool(x["wrong"]) and x["disguise"]
        total["why: " + str(x["why"])] += 1
        for k in x["sources"]:
            total["with " + k] += 1
        for k in x["wrong"]:
            total["wrong " + k] += 1


def make(a):
    from porygon.v2.model import load
    from scripts.netv2_ledger.deep import PackedHost, evaluate_by
    from scripts.netv2_ledger.ledger import rng, words
    nets = [load(x, a.device).eval() for x in (a.net, a.foe)]
    with a.out.open("x") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger/host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, any(getattr(x, "own_tera_visible", False) for x in nets))
        print(json.dumps({"kind": "config", **{k: str(v) for k, v in vars(a).items()}, "sha": [hashlib.sha256(x.read_bytes()).hexdigest()[:16] for x in (a.net, a.foe)]}), file=out, flush=True)
        began, errors = time.time(), 0
        for start in range(0, a.games, a.batch):
            ids = range(start, min(a.games, start + a.batch))
            total = {str(g): Counter() for g in ids}
            gens = {str(g): rng(a.seed, 1, g, 0) for g in ids}
            states = host.call("new", batch=[{"id": str(g), "seed": words(a.seed, 0, g, 3), "teamSeeds": [words(a.seed, 0, g, 1), words(a.seed, 0, g, 2)]} for g in ids])
            while states:
                for s in states:
                    if "terminal" in s or "error" in s:
                        errors += "error" in s or not s["terminal"]
                        t = total[s["id"]]
                        print(json.dumps({"kind": "game", "id": s["id"], "ok": bool(s.get("terminal")), "turn": s.get("turn"), **{k: round(v, 6) for k, v in t.items()}, "examples": out_of[s["id"]] if s["id"] in out_of else []}), file=out, flush=True)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                joint = [s["id"] for s in states if s["joint"]]
                for r in host.call("grade", batch=[{"id": i, "focal": int(i) % 2} for i in joint]) if joint else ():
                    if "error" in r:
                        errors += 1
                        print(json.dumps({"kind": "error", **r}), file=out, flush=True)
                        continue
                    t = total[r["id"]]
                    t["decisions"] += 1
                    t["ms"] += r["ms"]
                    add(t, r["rows"])
                    for x in r["rows"]:
                        for k in x.get("wrong", ()):
                            e = out_of.setdefault(r["id"], [])
                            if len(e) < 6 and [x["key"], k] not in [y[:2] for y in e]:
                                e.append([x["key"], k, x["disguise"], next(s["turn"] for s in states if s["id"] == r["id"])])
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                chosen = {}
                for (s, side, _), (legal, p, _) in zip(flat, evaluate_by(nets, [int(d != int(s["id"]) % 2) for s, d, _ in flat], host, [o for *_, o in flat], a.device, .5), strict=True):
                    chosen.setdefault(s["id"], []).append({"side": side, "action": int(gens[s["id"]].choice(legal, p=p))})
                states = host.call("step", batch=[{"id": i, "choices": sorted(c, key=lambda c: c["side"])} for i, c in chosen.items()])
        print(json.dumps({"kind": "end", "errors": errors, "seconds": round(time.time() - began)}), file=out, flush=True)
        proc.stdin.close()


out_of = {}  # game -> [Pokemon, source, team with an Illusion user, turn] of real sets that were thrown out


def score(folder, samples=10000):
    games, info = [], Counter()
    for f in sorted(folder.glob("*.jsonl")):
        rows = [json.loads(x) for x in f.open()]
        assert rows[-1]["kind"] == "end", f
        info["errors"] += rows[-1]["errors"]
        games += [x for x in rows if x["kind"] == "game"]
    for x in games:
        info.update({k: v for k, v in x.items() if k not in ("kind", "id", "ok", "turn", "examples")})
    graded = [x for x in games if x.get("n")]
    mean = {k: np.array([x.get(k, 0) / x["n"] for x in graded]) for k in ("p", "q", "one_p", "one_q", "right_p", "right_q", "item_p", "item_q", "changed")}
    act = [x for x in graded if x.get("active_n")]
    active = {k: np.array([x[f"active_{k}"] / x["active_n"] for x in act]) for k in "pq"}
    g = np.random.default_rng(0)
    draw = lambda n: g.multinomial(n, np.full(n, 1 / n), size=samples)  # noqa: E731 - whole games, paired
    a, b = draw(len(graded)), draw(len(act))
    cut = lambda w, x, y: (1 - y.sum() / x.sum(), *np.quantile(1 - (w @ y) / (w @ x), [.025, .975]))  # noqa: E731
    out = {"games": len(games), "graded": len(graded), "errors": info["errors"], "loss": [mean["p"].mean(), mean["q"].mean()], "reduction": cut(a, mean["p"], mean["q"]), "active": cut(b, active["p"], active["q"]), "single moves": cut(a, mean["one_p"], mean["one_q"]),
           "all four right": [mean["right_p"].mean(), mean["right_q"].mean()], "right item": [mean["item_p"].mean(), mean["item_q"].mean()], "changed": mean["changed"].mean(),
           "affected": info["affected"], "excluded": info["excluded"], "excluded with a disguise": info["excluded in a team with a disguise"], "ms a decision": info["ms"] / max(1, info["decisions"])}
    out["excluded share"] = info["excluded"] / max(1, info["affected"])
    passed = out["reduction"][0] >= .05 and out["reduction"][1] > 0 and out["active"][0] > 0 and out["single moves"][0] >= 0 and out["excluded share"] < .001 and not info["errors"]
    for k, v in out.items():
        print(f"{k:26s}", " ".join(f"{x:.5g}" for x in v) if isinstance(v, (list, tuple)) else f"{v:.5g}")
    print({k: round(v) for k, v in info.items() if k.startswith(("why", "with", "wrong", "lost", "real"))})
    print("examples", [(x["id"], *y) for x in games for y in x["examples"]][:30])
    print("PASS" if passed else "FAIL", "(the other two conditions, no leak and the same games without DEDUCE, are checked apart)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("net", "foe", "out", "score"):
        ap.add_argument("--" + n, type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    score(args.score) if args.score else make(args)
