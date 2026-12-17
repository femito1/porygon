"""BLIND (PREREG.md): are the moves that our network dismisses and the playouts prefer really better, or lucky?
One random decision after another from recorded arena games: the playouts of FREE twice, with independent worlds and dice. What the first run picks is judged by the second,
and if that pick is a move below 1%, also by playing it and MIX's move to the end of the battle, with fresh worlds and no critic.
python -m scripts.netv2_blind.measure NET P4 STREAMS OUT.jsonl WORKER WORKERS GAMES PER_GAME"""
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import evaluate
from scripts.netv2_ledger.deepplayer import DeepSearcher
from scripts.netv2_ledger.extplayer import SERVER_ONLY

NAME = "femito-porygon"


def decisions(path):
    """(messages so far, our seat, what we played) at the first answer to each request."""
    stream, focal, out, known = [], None, [], set()
    for _, m in json.load(gzip.open(path)):
        if m.startswith("ANSWER"):
            answer, _, request = m[7:].partition("|")
            if focal is not None and not (request and request in known):  # a refused choice is answered again
                out.append((len(stream), focal, answer))
            known.add(request)
            continue
        lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
        for x in lines:
            p = x.split("|")
            if len(p) > 3 and p[1] == "player" and p[3] == NAME:
                focal = int(p[2][1]) - 1
        if lines:
            stream.append("\n".join(lines))
    return stream, out


def main():
    net, p4, streams, out = map(Path, sys.argv[1:5])
    worker, workers, games, per = map(int, sys.argv[5:9])
    s = DeepSearcher(load(net, "cuda").eval(), weights=[.125] * 8, worlds=64, chunk=64, seconds=300, device="cuda", first=1.0, later=1.0, other=str(p4), min_prob=0.0, tau=0.0)
    files = random.Random(9121700).sample(sorted(streams.glob("*.json.gz")), games)
    done = {json.loads(x)["game"] for x in open(out)} if out.exists() else set()
    for f in files[worker::workers]:
        if f.name in done:
            continue
        stream, asked = decisions(f)
        rows, dice = [], random.Random(f.name)
        for k in dice.sample(range(len(asked)), len(asked)):  # in random order until `per` positions with a choice to make are found; each attempt is written down
            if sum(x["status"] != "no choice" for x in rows) >= per:
                break
            n, focal, played = asked[k]
            s.n = int(hashlib.sha256(f"{f.name} {k}".encode()).hexdigest()[:8], 16)  # keys every draw, whichever worker comes here
            root, t, row = f"r{k}", time.monotonic(), {"game": f.name, "k": k, "status": "no choice"}
            rows.append(row)
            try:
                r = s.host.call("ext", batch=[{"id": root, "stream": stream[:n], "focal": focal, "username": NAME}])[0]
                if "error" in r:
                    row["status"] = "ext: " + r["error"][:100]
                    continue
                legal, p, v = evaluate(s.net, s.host, [r["obs"]], "cuda", .5)[0]
                menu = [(int(x), float(q)) for x, q in zip(legal, p)]
                if r["move"] and len(menu) >= 2:
                    row.update(status="ok", turn=r["turn"], v=v, prior=dict(menu), names={x: s.host.call("echoice", batch=[{"id": root, "action": x}])[0]["choice"] for x, _ in menu}, played=played)

                    def look(seed, moves, finish=False):
                        s.seed, s.finish, before = seed, finish, s.stats["worlds"]
                        q = s.score(root, focal, moves, r["turn"], time.monotonic() + 300)
                        return q, s.stats["worlds"] - before
                    row["a"], row["na"] = look(1, menu)
                    row["b"], row["nb"] = look(2, menu)
                    if row["a"] is None or row["b"] is None:
                        row["status"] = "too few worlds"
                    else:
                        a = row["a"]
                        free, seen = max(a, key=a.get), [x for x, q in menu if q >= .01]
                        mix = max(seen, key=lambda x: a[x] + .01 * np.log(dict(menu)[x]))
                        row.update(free=free, mix=mix)
                        if dict(menu)[free] < .01:
                            row["end"], row["nend"] = look(3, [(x, q) for x, q in menu if x in (free, mix)], True)
                s.host.call("eforget", batch=[{"id": root}])
            except Exception as e:  # noqa: BLE001 - one odd position must not end the run
                row["status"] = "failed: " + repr(e)[:200]
                if s.proc.poll() is not None:
                    raise
            row["s"] = round(time.monotonic() - t, 1)
        with open(out, "a") as o:
            o.write("".join(json.dumps(x) + "\n" for x in rows or [{"game": f.name, "status": "no answers"}]))


main()
