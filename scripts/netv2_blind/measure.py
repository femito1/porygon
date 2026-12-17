"""BLIND (PREREG.md): are the moves that our network dismisses and the playouts prefer really better, or lucky?
One random decision after another from recorded arena games: the playouts of FREE twice, with independent worlds and dice. What the first run picks is judged by the second.
python -m scripts.netv2_blind.measure NET P4 STREAMS OUT.jsonl WORKER WORKERS GAMES PER_GAME"""
import gzip
import json
import random
import sys
import time
from pathlib import Path

from porygon.v2.model import load
from scripts.netv2_ledger.deep import evaluate
from scripts.netv2_ledger.deepplayer import DeepSearcher
from scripts.netv2_ledger.extplayer import SERVER_ONLY

NAME = "femito-porygon"


def decisions(path):
    """(messages so far, our seat) at each of our answers."""
    stream, focal, out = [], None, []
    for _, m in json.load(gzip.open(path)):
        if m.startswith("ANSWER"):
            if focal is not None:
                out.append((len(stream), focal, m.split("|")[0][7:]))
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
        rows = []
        for k in sorted(random.Random(f.name).sample(range(len(asked)), min(per, len(asked)))):
            n, focal, played = asked[k]
            s.n += 1
            root = f"r{s.n}"
            t = time.monotonic()
            try:
                r = s.host.call("ext", batch=[{"id": root, "stream": stream[:n], "focal": focal, "username": NAME}])[0]
                if "error" in r or not r["move"]:
                    continue
                legal, p, v = evaluate(s.net, s.host, [r["obs"]], "cuda", .5)[0]
                menu = [(int(x), float(q)) for x, q in zip(legal, p)]
                if len(menu) >= 2:
                    q = []
                    for seed in (1, 2):
                        s.seed = seed  # every draw of the playouts is keyed by it
                        q.append(s.score(root, focal, menu, r["turn"], time.monotonic() + 300))
                    if None not in q:
                        names = {x: s.host.call("echoice", batch=[{"id": root, "action": x}])[0]["choice"] for x, _ in menu}
                        rows.append({"game": f.name, "turn": r["turn"], "v": v, "prior": dict(menu), "a": q[0], "b": q[1], "names": names, "played": played, "s": round(time.monotonic() - t, 1)})
                s.host.call("eforget", batch=[{"id": root}])
            except Exception as e:  # noqa: BLE001 - one odd position must not end the run
                print(f.name, k, repr(e)[:300], flush=True)
                if s.proc.poll() is not None:
                    raise
        with open(out, "a") as o:
            o.write("".join(json.dumps(x) + "\n" for x in rows or [{"game": f.name}]))


main()
