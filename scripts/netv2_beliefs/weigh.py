"""Does the raw network choose better if the chances of the opponent's hidden moves follow from its past orders? (PREREG.md, step 2) The decisions of the finished pilot again (oracle.py). At each, 64 opposing
teams are drawn as in the search and weighed by the orders given so far (deep.choice_evidence). The network keeps its usual observation; only the chance of each hidden move is multiplied by (weighted share of
the teams with it) / (plain share). Arms: `told`; `shuffled`, the same weights handed to the teams at random; `real`, the true moves (cheats: the most this change could do).
python -m scripts.netv2_beliefs.weigh --net NET --human P4 --pilot DIR --shard K --device cpu --out FILE;   python -m scripts.netv2_beliefs.weigh --score DIR_OF_OUT --pilot DIR"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

SEED, GAMES, RATE, TEAMS, TRUST = 8301000, 25, .15, 64, .5  # of the pilot; teams and trust as in evidence.py and INFORMED
ARMS = ("told", "shuffled", "real")


def ratios(teams, w):
    """Pokemon -> move -> how much likelier it is with the teams weighted by w (sum 1) than with equal weights."""
    new, old = {}, {}
    for t, x in zip(teams, w, strict=True):
        for mon in t:
            for m in {"".join(c for c in m.lower() if c.isalnum()) for m in mon["set"]["moves"]}:
                k = mon["key"], m
                new[k], old[k] = new.get(k, 0) + x, old.get(k, 0) + 1 / len(teams)
    out = {}
    for (mon, m), x in old.items():
        out.setdefault(mon, {})[m] = new[mon, m] / x
    return out


def make(a):
    from porygon.v2.model import load
    from scripts.netv2_ledger.deep import PackedHost, choice_evidence, evaluate
    from scripts.netv2_ledger.ledger import rng, words
    from scripts.netv2_ledger.replies import order
    net, human, seed = load(a.net, a.device).eval(), load(a.human, a.device).eval(), SEED + a.shard
    known = {(x["id"], x["turn"]): x["prior"] for x in map(json.loads, (a.pilot / "done" / f"{a.shard}.jsonl").open()) if x["kind"] == "root"}
    with a.out.open("x") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        why, n, off, errors = Counter(), 0, 0, 0
        for start in range(0, GAMES, 8):
            ids = range(start, min(GAMES, start + 8))
            gens, focal = {str(g): rng(seed, 1, g, 0) for g in ids}, {str(g): g % 2 for g in ids}
            states, step = host.call("new", batch=[{"id": str(g), "seed": words(seed, 0, g, 3), "teamSeeds": [words(seed, 0, g, 1), words(seed, 0, g, 2)]} for g in ids]), 0
            asked = {i: [] for i in focal}  # (saved root, length of our stream, turn) of the first move request of every turn so far
            while states:
                errors += sum("error" in s for s in states)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
                stream = {r["id"]: r["stream"] for r in host.call("stream", batch=[{"id": s["id"], "focal": focal[s["id"]]} for s in states if s["joint"]])}
                chosen = {}
                for (s, side, obs), (legal, p, _) in zip(flat, evaluate(net, host, [o for *_, o in flat], a.device, .5), strict=True):
                    i = s["id"]
                    chosen.setdefault(i, {})[side] = int(gens[i].choice(legal, p=p))
                    if not s["joint"] or side != focal[i] or (i, s["turn"]) not in known:
                        continue
                    old, mine = known[i, s["turn"]], {str(x): float(q) for x, q in zip(legal, p) if q >= .01}
                    if set(mine) != set(old) or max(abs(mine[x] - old[x]) for x in old) > .01:
                        off += 1  # the game has left the pilot's path
                        continue
                    key = (int(i), side, step)
                    past = [(root, o) for root, at, _ in asked[i] if (o := order([x for m in stream[i][at:] for x in m.split("\n")], 1 - side)) is not None]
                    host.call("isave", batch=[{"id": i, "root": "now", "focal": side}])
                    made = host.call("world", batch=[{"id": f"w{k}", "root": "now", "seed": words(seed, 3, *key, k), "worldSeed": words(seed, 5, *key, k), "look": True, "team": True, "exact": True} for k in range(TEAMS)])
                    host.call("forget", batch=[{"id": i, "root": "now"}])
                    teams, tables, ess = [w["team"] for w in made if w.get("team")], [{}, {}], None
                    if len(teams) >= TEAMS / 2 and past:
                        e = TRUST * choice_evidence([net, human], host, past, teams, key, seed, a.device, why)
                        w = np.exp(e - e.max())
                        w /= w.sum()
                        ess = float(1 / (w ** 2).sum())
                        tables = [ratios(teams, w), ratios(teams, rng(seed, 10, *key).permutation(w))]
                    else:
                        why["teams not drawn" if past else "no past orders"] += 1
                    [r] = host.call("tilt", batch=[{"id": i, "focal": side, "tables": tables}])
                    assert r["same"] == obs, "the observation changed"
                    views = [*r["obs"], r["real"]]
                    answers = evaluate(net, host, views, a.device, .5)
                    assert all(list(x) == list(legal) for x, *_ in answers)
                    n += 1
                    print(json.dumps({"id": i, "turn": s["turn"], "past": len(past), "teams": len(teams), "ess": ess, "p": dict(zip(map(str, legal), p.round(7).tolist())),
                                      **{arm: dict(zip(map(str, legal), q.round(7).tolist())) for arm, (_, q, _) in zip(ARMS, answers, strict=True)}}), file=out, flush=True)
                now = [s for s in states if s["joint"] and (not asked[s["id"]] or asked[s["id"]][-1][2] < s["turn"])]  # a trapped player is asked twice in a turn: one order, counted once
                host.call("isave", batch=[{"id": s["id"], "root": f"{s['id']}!{step}", "focal": focal[s["id"]]} for s in now])
                for s in now:
                    asked[s["id"]].append((f"{s['id']}!{step}", len(stream[s["id"]]), s["turn"]))
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
                step += 1
            host.call("forget", batch=[{"id": r, "root": r} for x in asked.values() for r, *_ in x])
        print(json.dumps({"end": True, "roots": n, "known": len(known), "off_path": off, "errors": errors, "why": dict(why)}), file=out, flush=True)
        proc.stdin.close()


def score(a):
    rows, games, info, why, use, trick = [], {}, Counter(), Counter(), [], []
    for f in sorted(a.score.glob("*.jsonl"), key=lambda f: int(f.stem)):
        r = [json.loads(x) for x in f.open()]
        assert r[-1].get("end") and not r[-1]["errors"], f
        why.update(r[-1]["why"])
        info.update({"shards": 1, **{k: r[-1][k] for k in ("roots", "known", "off_path")}})
        pilot = [json.loads(x) for x in (a.pilot / "done" / f.name).open()]
        games.update({(f.stem, x["id"]): len(games) + j for j, x in enumerate(y for y in pilot if y["kind"] == "game")})
        truth = {(x["id"], x["turn"]): x["truth"] for x in pilot if x["kind"] == "root"}
        assert len({(x["id"], x["turn"]) for x in r[:-1]}) == len(r) - 1 == r[-1]["roots"], f"{f}: a decision was counted twice"
        tricks = {(x["id"], x["turn"]): x["trick"] for x in map(json.loads, (a.tricks / f.name).open())} if a.tricks else {}
        for x in r[:-1]:
            t, legal = truth[x["id"], x["turn"]], list(x["p"])
            p = np.array([x["p"][k] for k in legal])
            real = np.array([np.mean(t[k]) / 2 if k in t else np.nan for k in legal])
            scored = ~np.isnan(real)
            now = (p * np.where(scored, real, 0)).sum() / p[scored].sum()
            use.append((x["past"], x["ess"] or TEAMS))
            line, shift = [games[f.stem, x["id"]]], {arm: np.array([x[arm][k] for k in legal]) - p for arm in ARMS}
            trick.append(tricks.get((x["id"], x["turn"]), False))
            for d in (*shift.values(), shift["told"] - shift["shuffled"]):
                missing = d[~scored]  # a move without a stored value counts as `now` in the estimate, as a loss or a win in the bounds
                line += [(d * np.where(scored, real - now, 0)).sum(), np.minimum(missing * -now, missing * (1 - now)).sum(), np.maximum(missing * -now, missing * (1 - now)).sum(), .5 * np.abs(d).sum()]
            rows.append(line)
    z, n, use = np.array(rows), len(games), np.array(use)
    print(dict(info), n, "games;", dict(why))
    print(f"past orders used: mean {use[:, 0].mean():.1f}, none in {100 * (use[:, 0] == 0).mean():.1f}%; effective teams of {TEAMS}: median {np.median(use[:, 1]):.0f}, 10% below {np.quantile(use[:, 1], .1):.0f}")
    g = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000)

    def show(name, d, low, high, moved):
        total = 100 * np.bincount(z[:, 0].astype(int), weights=d, minlength=n) / RATE
        lo, hi = np.quantile(g @ total / n, [.025, .975])
        unit = 100 / RATE / n
        print(f"{name:20s} {total.mean():+7.3f} [{lo:+7.3f}, {hi:+7.3f}] points per 100 games; {total.mean() + unit * low:+6.2f} to {total.mean() + unit * high:+6.2f} if the moves without a value were the worst or the best; policy moved {100 * moved:.1f}%")

    for j, arm in enumerate((*ARMS, "told - shuffled")):
        c = z[:, 1 + 4 * j:5 + 4 * j]
        show(arm, c[:, 0], c[:, 1].sum(), c[:, 2].sum(), c[:, 3].mean())
    if a.tricks:
        ok = ~np.array(trick)
        show("told, no item swaps", z[:, 1] * ok, (z[:, 2] * ok).sum(), (z[:, 3] * ok).sum(), (z[:, 4] * ok).mean())
        print(f"decisions after the opponent was handed an item by Trick or Switcheroo: {100 * (~ok).mean():.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path)
    ap.add_argument("--human", type=Path)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--shard", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--score", type=Path)
    ap.add_argument("--tricks", type=Path, help="tricks.py")
    args = ap.parse_args()
    score(args) if args.score else make(args)
