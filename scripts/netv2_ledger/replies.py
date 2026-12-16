"""How well does the network that plays the opponent in our search predict what opponents really do? At each recorded move request of our arena games, sets are drawn as in the search, and
the network chooses for the opponent from its side of each drawn world; the mean over the worlds is scored on the order that the opponent then gave. All opponents together; nothing is fitted
to any of them. An order that did not show (it fainted or was stopped first) or was forced is left out.
python -m scripts.netv2_ledger.replies NET STREAMS GAMES BOT_NAME|seat OUT.jsonl [DEVICE]"""
import gzip
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, evaluate
from scripts.netv2_ledger.extplayer import SERVER_ONLY
from scripts.netv2_ledger.ledger import words

WORLDS, TEMPS = 16, (2.0, 1.4, 1.0, .7, .5, .35)


def to_id(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def order(lines, seat):
    """The first order of `seat` that shows in the messages of one turn: ('move', id, tera), ('switch', name, False), or None."""
    tera = False
    for x in lines:
        p = x.split("|")
        if len(p) < 3:
            if len(p) > 1 and p[1] in ("upkeep", "turn"):
                return None
            continue
        mine = p[2].startswith(f"p{seat + 1}")
        if p[1] in ("upkeep", "turn", "win", "tie"):
            return None
        if mine and (p[1] in ("faint", "drag", "cant", "replace") or (p[1] == "-start" and p[3] == "Encore")):  # Encore replaces the order given before
            return None
        if mine and p[1] == "-terastallize":
            tera = True
        if mine and p[1] == "switch":
            return None if "[from]" in x else ("switch", to_id(p[2].split(": ", 1)[1]), False)
        if mine and p[1] == "move":
            return None if "[from]" in x else ("move", to_id(p[3]), tera)
    return None


def key(choice):
    if not choice:
        return None
    kind, _, rest = choice.partition(" ")
    if kind == "switch":
        return "switch", to_id(rest), False
    if kind != "move":
        return None
    tera = rest.endswith(" terastallize")
    return "move", to_id(rest.removesuffix(" terastallize")), tera


def main():
    net, name, out, device = load(Path(sys.argv[1]), sys.argv[6] if len(sys.argv) > 6 else "cpu").eval(), sys.argv[4], open(sys.argv[5], "x"), sys.argv[6] if len(sys.argv) > 6 else "cpu"
    info, done = Counter(), set()
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        for number, f in enumerate(sorted(Path(sys.argv[2]).glob("*.json.gz"))[-int(sys.argv[3]):]):
            stream, focal, jobs = [], None, []
            log = [m for _, m in json.load(gzip.open(f))]
            foe = None
            if sys.argv[4] == "seat":  # our own games (deep.py --streams)
                name = f"p{int(f.name.split('.')[0][-1]) + 1}"
            for at, m in enumerate(log):
                if m.startswith("ANSWER"):
                    if (number, m.rsplit("|", 1)[-1]) in done:  # a second answer to the same request
                        continue
                    done.add((number, m.rsplit("|", 1)[-1]))
                    after = [x for later in log[at + 1:at + 12] if not later.startswith("ANSWER") for x in later.split("\n")[1:]]
                    if focal is not None and (o := order(after, 1 - focal)) is not None:
                        known = {to_id(p[2].split(": ", 1)[1]) for y in stream for x in y.split("\n") if len(p := x.split("|")) > 2 and p[1] in ("switch", "drag") and p[2].startswith(f"p{2 - focal}")}
                        if o[0] == "switch" and o[1] not in known:
                            o = ("switch", "new", False)  # a Pokemon not seen before: which one, nobody can know
                        jobs.append((len(stream), o, known))
                    continue
                lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
                for x in lines:
                    p = x.split("|")
                    if len(p) > 3 and p[1] == "player" and p[3]:
                        if p[3] == name:
                            focal = int(p[2][1]) - 1
                        else:
                            foe = p[3]
                if lines:
                    stream.append("\n".join(lines))
            for start in range(0, len(jobs), 8):
                part = {f"g{k}": jobs[k] for k in range(start, min(len(jobs), start + 8))}
                roots = {r["id"]: r for r in host.call("ext", batch=[{"id": i, "stream": stream[:n], "focal": focal, "username": name} for i, (n, *_) in part.items()])}
                ok = [i for i, r in roots.items() if "error" not in r and r["move"]]
                info["not a move request or not read"] += len(part) - len(ok)
                made = host.call("world", batch=[{"id": f"{i}@{k}", "root": i, "seed": words(77, number, int(i[1:]), k, 0), "worldSeed": words(77, number, int(i[1:]), k, 1), "named": True} for i in ok for k in range(WORLDS)])
                good = [w for w in made if w.get("sampled") and w.get("obs")]
                info["worlds failed"] += len(made) - len(good)
                seen = {}
                for w, (legal, p, v) in zip(good, evaluate(net, host, [w["obs"] for w in good], device, 1.0) if good else [], strict=True):
                    i = w["id"].split("@")[0]
                    (_, want, known), keys = part[i], [key(w["names"][a]) for a in legal]
                    keys = [("switch", "new", False) if k and k[0] == "switch" and k[1] not in known else k for k in keys]
                    row = []
                    for t in TEMPS:
                        q = p ** (1 / t)
                        q /= q.sum()
                        row.append([sum(x for x, k in zip(q, keys) if k == want), sum(x for x, k in zip(q, keys) if k and k[0] == "switch"), sum(x for x, k in zip(q, keys) if k and k[2])])
                    seen.setdefault(i, []).append((row, len(set(keys)), want not in keys, v))
                for i, rows in seen.items():
                    q = np.mean([r[0] for r in rows], 0)
                    print(json.dumps({"game": number, "foe": foe, "turn": roots[i]["turn"], "order": part[i][1], "p": q[:, 0].tolist(), "switch": q[:, 1].tolist(), "tera": q[:, 2].tolist(),
                                      "legal": float(np.mean([r[1] for r in rows])), "impossible": float(np.mean([r[2] for r in rows])), "v": float(np.mean([r[3] for r in rows]))}), file=out, flush=True)
                host.call("forget", batch=[{"id": w["id"], "root": w["id"]} for w in made if w.get("sampled")])
                host.call("eforget", batch=[{"id": i} for i in part])
        print(dict(info))
        proc.stdin.close()


if __name__ == "__main__":
    main()
