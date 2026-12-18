"""AGAIN (PREREG.md): our playouts assume that after this turn the raw network takes over, but the real bot searches again at its next request. Does that change which move is best now?
One random decision after another from recorded arena games. The search of FREE runs twice (Q1 chooses, Q2 judges). For its best moves the next turn is played in Showdown in sampled worlds up to
our next ordinary request; there a small search, from nothing but what we would have seen by then, picks our move. That move (arm 2), the network's favourite (arm 1) and a draw from the network (arm 0,
as in our playouts) are played on from the same battle, with the same opponent's order and the same seed.
c(a) = mean value with the searched follow-up minus mean value with the drawn one. Two independent sets of worlds: c from one set chooses, c from the other judges.
python -m scripts.netv2_again.measure NET P4 STREAMS OUT.jsonl WORKER WORKERS GAMES [key=value ...]
GAMES is a registered JSON manifest, or a count for a timing run."""
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import load
from scripts.netv2_blind.positions import NAME, decisions
from scripts.netv2_ledger.deep import PackedHost, evaluate, evaluate_by, playouts
from scripts.netv2_ledger.deepplayer import DeepSearcher
from scripts.netv2_ledger.ledger import rng, words

S = dict(finalists=3, outer=16, inner=16, inner_depth=4, dice=2, depth=8, seed=9121900)
SEATS = ("p1", "p2")


class Again:
    """`slow`: Showdown, whose copies keep both players' message streams; `fast`: the searcher with its Rust simulator."""

    def __init__(self, fast, slow):
        self.s, self.slow, self.net, self.p4, self.why = fast, slow, fast.net, fast.foe["other"], Counter()

    def choose(self, states, key, names, focal):
        """One round of orders by the raw networks for every live state: ours at 0.5, the opponent's (our net in even worlds, the human clone in odd ones) at 1."""
        flat = [(s, d["side"], d["obs"]) for s in states for d in s["decisions"]]
        which = [0 if side == focal else names[s["id"]]["world"] % 2 for s, side, _ in flat]
        cool = evaluate_by([self.net, self.p4], which, self.slow, [o for *_, o in flat], "cuda", .5)
        out = {}
        for (s, side, _), (legal, p, v) in zip(flat, cool, strict=True):
            if side != focal:
                p = p ** .5 / (p ** .5).sum()  # back from 0.5 to 1
            n = names[s["id"]]
            asked = n.setdefault("asked", Counter())  # a draw is named by turn, seat and count, so that a forced switch in one arm does not shift the draws of later turns
            x = int(rng(S["seed"], 4, *key, *n["dice"], s["turn"], side, asked[s["turn"], side]).choice(legal, p=p))
            asked[s["turn"], side] += 1
            out.setdefault(s["id"], {})[side] = (x, v)
        return out

    def outer(self, root, focal, moves, key, turn, part):
        """Play each of `moves` in the worlds of set `part` up to our next ordinary request. {(world, move): value of a finished battle, or the saved position}."""
        host = self.slow
        ks = [part * S["outer"] + k for k in range(S["outer"])]
        made = host.call("world", batch=[{"id": f"{root}@{k}", "root": root, "seed": words(S["seed"], 3, *key, k), "worldSeed": words(S["seed"], 5, *key, k)} for k in ks])
        self.why.update("world: " + (w.get("error") or w.get("reason"))[:80] for w in made if not w.get("sampled"))
        made = [w for w in made if w.get("sampled")]
        asked = [w for w in made if w["obs"]]
        k_of = {w["id"]: int(w["id"].rsplit("@", 1)[1]) for w in made}
        replies = {}
        for w, (legal, p, _) in zip(asked, evaluate_by([self.net, self.p4], [k_of[w["id"]] % 2 for w in asked], host, [w["obs"] for w in asked], "cuda", 1.0) if asked else [], strict=True):
            replies[w["id"]] = int(rng(S["seed"], 6, *key, k_of[w["id"]]).choice(legal, p=p))
        forks, names = [], {}
        for w in made:
            for a in moves:
                i = f"{w['id']}:{a}"
                names[i] = {"world": k_of[w["id"]], "move": a, "dice": (k_of[w["id"]],)}
                reply = [{"side": 1 - focal, "action": replies[w["id"]]}] if w["id"] in replies else []
                forks.append({"id": i, "root": w["id"], "seed": words(S["seed"], 3, *key, k_of[w["id"]]), "choices": sorted([{"side": focal, "action": a}, *reply], key=lambda c: c["side"])})
        states, out = host.call("fork", batch=forks) if forks else [], {}
        if made:
            host.call("forget", batch=[{"id": w["id"], "root": w["id"]} for w in made])
        while states:
            go = []
            for s in states:
                n = names[s["id"]]
                at = (n["world"], n["move"])
                if "error" in s:
                    self.why["outer: " + s["error"][:80]] += 1
                elif s.get("terminal") is False:
                    self.why["outer: cut off"] += 1
                elif "terminal" in s:
                    out[at] = {"end": .5 if s["winner"] not in SEATS else float(s["winner"] == SEATS[focal])}
                elif s["joint"] and s["turn"] > turn:
                    out[at] = {"id": s["id"], "turn": s["turn"], "obs": {d["side"]: d["obs"] for d in s["decisions"]}}
                else:
                    go.append(s)
            orders = self.choose(go, (*key, 1), names, focal) if go else {}
            states = host.call("step", batch=[{"id": i, "choices": [{"side": x, "action": o[x][0]} for x in sorted(o)]} for i, o in orders.items()]) if go else []
        return out

    def follow(self, live, focal, key):
        """At each saved position our next move by a small search that knows our own messages only. {at: action or None}"""
        at = list(live)
        streams = [r["stream"] for r in self.slow.call("stream", batch=[{"id": live[a]["id"], "focal": focal} for a in at])]
        ids = {a: f"n{j}" for j, a in enumerate(at)}
        made = self.s.host.call("ext", batch=[{"id": ids[a], "stream": x, "focal": focal, "username": NAME} for a, x in zip(at, streams, strict=True)])
        jobs, views = {}, {a: r["obs"] for a, r in zip(at, made, strict=True) if "error" not in r and r["move"]}
        self.why["follow: position not rebuilt"] += len(at) - len(views)
        self.why["follow: our view differs"] += sum(o != live[a]["obs"][focal] for a, o in views.items())
        for a, (legal, p, v) in zip(views, evaluate(self.net, self.s.host, list(views.values()), "cuda", .5) if views else [], strict=True):
            live[a].update(prior=dict(zip(map(int, legal), map(float, p))), v=float(v))
            if len(legal) >= 2:
                jobs[ids[a]] = (focal, [(int(x), float(q)) for x, q in zip(legal, p)], (*key, 2, *a), live[a]["turn"])
        q = playouts(self.net, self.s.host, jobs, worlds=S["inner"], depth=S["inner_depth"], temp=.5, device="cuda", seed=S["seed"], why=self.why, limit=4096, least=.5, **self.s.foe) if jobs else {}
        self.s.host.call("eforget", batch=[{"id": i} for i in ids.values()])
        self.why["follow: search gave nothing, the network's draw stays"] += sum(q.get(i) is None for i in jobs)
        return {a: (max(m, key=lambda x: m[x].mean()) if (m := q.get(ids[a])) else None) for a in at}

    def onward(self, live, picks, focal, key):
        """The three follow-ups from every saved position, same opponent's order and same seed. {(at, dice): [(mean value over turns 2..depth, last value, differs from the draw) for each arm]}"""
        host, forks, names, plan = self.slow, [], {}, {}
        for x in live.values():
            host.call("save", batch=[{"id": x["id"], "root": "s" + x["id"]}])
        foe = evaluate_by([self.net, self.p4], [a[0] % 2 for a in live], host, [x["obs"][1 - focal] for x in live.values()], "cuda", 1.0)
        for (a, x), (legal, p, _) in zip(live.items(), foe, strict=True):
            mine, q = list(x["prior"]), np.array(list(x["prior"].values()))
            for d in range(S["dice"]):
                g = rng(S["seed"], 8, *key, *a, d)
                reply, raw = int(g.choice(legal, p=p)), int(g.choice(mine, p=q / q.sum()))
                arms = plan[a, d] = (raw, mine[int(q.argmax())], raw if picks[a] is None else picks[a])
                for action in set(arms):  # the same order is the same battle: played once
                    i = f"{x['id']}~{d}~{action}"
                    names[i] = {"world": a[0], "move": a[1], "dice": (*a, d), "of": (a, d, action), "turn": x["turn"], "trail": []}
                    forks.append({"id": i, "root": "s" + x["id"], "seed": words(S["seed"], 9, *key, *a, d), "choices": sorted([{"side": focal, "action": action}, {"side": 1 - focal, "action": reply}], key=lambda c: c["side"])})
        states, depth = host.call("fork", batch=forks), S["depth"] - 1
        host.call("forget", batch=[{"id": "s" + x["id"], "root": "s" + x["id"]} for x in live.values()])
        host.call("drop", batch=[{"id": x["id"]} for x in live.values()])
        while states:
            go = []
            for s in states:
                n = names[s["id"]]
                if "error" in s or s.get("terminal") is False:
                    self.why["onward: " + s.get("error", "cut off")[:80]] += 1
                    n["trail"] = None
                elif "terminal" in s:
                    z = .5 if s["winner"] not in SEATS else float(s["winner"] == SEATS[focal])
                    n["trail"] += [z] * (depth - len(n["trail"]))
                else:
                    go.append(s)
            orders = self.choose(go, (*key, 3), names, focal) if go else {}
            full = set()
            for s in go:
                n = names[s["id"]]
                if s["joint"] and s["turn"] > n["turn"]:
                    n["turn"] = s["turn"]
                    n["trail"].append(float(orders[s["id"]][focal][1]))
                    if len(n["trail"]) >= depth:
                        full.add(s["id"])
            if full:
                host.call("drop", batch=[{"id": i} for i in full])
            left = [i for i in orders if i not in full]
            states = host.call("step", batch=[{"id": i, "choices": [{"side": x, "action": orders[i][x][0]} for x in sorted(orders[i])]} for i in left]) if left else []
        got = {n["of"]: (float(np.mean(n["trail"])), n["trail"][-1]) for n in names.values() if n["trail"] is not None and len(n["trail"]) == depth}
        return {(a, d): [(*got[a, d, x], x != arms[0]) for x in arms] for (a, d), arms in plan.items() if all((a, d, x) in got for x in arms)}

    def correction(self, root, focal, moves, key, turn, part):
        """Rows [world, move, value with the drawn, the favourite, the searched follow-up (means over turns 1..depth), the last value with each, how many follow-ups differ from the draw: favourite, searched],
        for the worlds in which every move could be played to the end."""
        at = self.outer(root, focal, moves, key, turn, part)
        live = {a: x for a, x in at.items() if "id" in x}
        picks = self.follow(live, focal, key) if live else {}
        for a in [a for a in live if "prior" not in live[a]]:  # not rebuilt: leaves the count, and with it its whole world
            self.slow.call("drop", batch=[{"id": live[a]["id"]}])
            del live[a], at[a]
        score = self.onward(live, picks, focal, key) if live else {}
        rows, w = [], 1 / S["depth"]
        for a, x in at.items():
            if "end" in x:
                rows.append([*a, *[x["end"]] * 6, 0, 0])
            elif all((a, d) in score for d in range(S["dice"])):
                z = np.array([score[a, d] for d in range(S["dice"])], float)  # dice, arm, (mean, last, differs)
                rows.append([*a, *(w * x["v"] + (1 - w) * z[:, :, 0].mean(0)), *z[:, :, 1].mean(0), *z[:, 1:, 2].sum(0)])
        whole = Counter(r[0] for r in rows)
        return [[float(v) if 1 < j < 8 else int(v) for j, v in enumerate(r)] for r in rows if whole[r[0]] == len(moves)]


def resume(out, config, assigned):
    with out.open("a+b") as f:
        f.seek(0)
        rows = []
        while line := f.readline():
            if not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))
                break
            rows.append(json.loads(line))
        if not rows:
            f.write((json.dumps(config) + "\n").encode())
        elif rows[0] != config:
            raise ValueError("worker file has different settings")
    done = {r["game"] for r in rows[1:]}
    if len(done) != len(rows[1:]) or not done <= set(assigned):
        raise ValueError("worker file has repeated or unassigned games")
    return done


def main():
    net, p4, streams, out = map(Path, sys.argv[1:5])
    worker, workers = map(int, sys.argv[5:7])
    games = sys.argv[7]
    for x in sys.argv[8:]:
        k, v = x.split("=")
        assert k in S, k
        S[k] = int(v)
    if games.isdecimal():
        names = sorted(x.name for x in streams.glob("*.json.gz"))
        used = set(json.loads(Path(__file__).with_name("blind-games.json").read_text()))
        files = random.Random(S["seed"]).sample([x for x in names if x not in used], int(games))
    else:
        files = json.loads(Path(games).read_text())
    assigned = files[worker::workers]
    config = {"kind": "config", **S, "worker": worker, "workers": workers, "games": len(files),
              "list": hashlib.sha256("\n".join(files).encode()).hexdigest(),
              "net": hashlib.sha256(net.read_bytes()).hexdigest(), "p4": hashlib.sha256(p4.read_bytes()).hexdigest()}
    done = resume(out, config, assigned)
    fast = DeepSearcher(load(net, "cuda").eval(), weights=[1 / S["depth"]] * S["depth"], worlds=64, chunk=64, seconds=300, device="cuda", first=1.0, later=1.0, other=str(p4), min_prob=0.0, tau=0.0)
    proc = subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    slow = PackedHost(proc, bool(getattr(fast.net, "own_tera_visible", False)), False)
    A = Again(fast, slow)
    for i in range(worker, len(files), workers):
        name = files[i]
        if name in done:
            continue
        stream, asked = decisions(streams / name)
        row, dice = {"game": name, "status": "no eligible position"}, random.Random(name)
        for k in dice.sample(range(len(asked)), len(asked)):
            n, focal, _ = asked[k]
            fast.n = i
            root, t = f"r{k}", time.monotonic()
            try:
                request = {"id": root, "stream": stream[:n], "focal": focal, "username": NAME}
                r = fast.host.call("ext", batch=[request])[0]
                if not r.get("move") and "error" not in r:
                    continue
                row["k"] = k
                if "error" in r:
                    raise ValueError(r["error"])
                legal, p, v = evaluate(fast.net, fast.host, [r["obs"]], "cuda", .5)[0]
                menu = [(int(x), float(q)) for x, q in zip(legal, p)]
                if len(menu) >= 2:
                    other = slow.call("ext", batch=[request])[0]
                    if "error" in other:
                        raise ValueError(other["error"])
                    row.update(status="ok", turn=r["turn"], v=float(v), prior=dict(menu))
                    lost = []  # worlds lost in q1, q2, c0, c1
                    for j, q in enumerate(("q1", "q2")):
                        fast.seed, was = S["seed"] + 1 + j, dict(fast.stats)
                        row[q] = fast.score(root, focal, menu, r["turn"], time.monotonic() + 3000)
                        lost.append(fast.worlds - fast.stats["worlds"] + was["worlds"])
                        assert fast.stats["cut_short"] == was["cut_short"], "a search ran out of time"
                    if row["q1"] is None or row["q2"] is None:
                        row["status"] = "too few worlds"
                    else:
                        best = sorted(row["q1"], key=row["q1"].get, reverse=True)[:S["finalists"]]
                        row["best"], none = best, "follow: search gave nothing, the network's draw stays"
                        was = A.why[none]
                        for part in (0, 1):
                            row[f"c{part}"] = A.correction(root, focal, best, (i, k), r["turn"], part)
                        row["unsearched"] = A.why[none] - was  # follow-ups where the draw stays because the small search had no world, as the real bot then plays its draw
                        row["lost"] = lost + [S["outer"] - len({x[0] for x in row[f"c{part}"]}) for part in (0, 1)]
                        if max(lost) > fast.worlds / 8 or sum(row["lost"][2:]) > S["outer"] / 4:
                            row["status"] = "too many worlds lost"
                else:
                    del row["k"]
                    continue
            except Exception as e:  # noqa: BLE001 - one odd position must not end the run
                row["status"] = "failed: " + repr(e)[:200]
                if isinstance(e, (BrokenPipeError, torch.cuda.OutOfMemoryError)) or "host stopped" in str(e) or fast.proc.poll() is not None or proc.poll() is not None:
                    raise  # the machine's fault, not the position's: nothing is written, and the next start does this game again
            finally:
                for host in (fast.host, slow):
                    with suppress(BrokenPipeError):
                        host.call("eforget", batch=[{"id": root}])
            row["s"] = round(time.monotonic() - t, 1)
            break
        with open(out, "a") as o:
            o.write(json.dumps(row, allow_nan=False) + "\n")
        print(name, row["status"], row.get("s"), {k: v for k, v in (A.why + fast.why).items() if v}, flush=True)


if __name__ == "__main__":
    main()
