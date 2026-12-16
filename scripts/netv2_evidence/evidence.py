"""Are the opponent's past choices evidence about its hidden sets? (PREREG.md) At the 4th, 12th, 20th ... recorded move request of an arena game, 64 opposing teams are drawn as in the search. Each is put
back into every earlier request of the same game, and two networks say how likely the order that the opponent then gave would have been with that team. Written: these likelihoods, what each team
predicts for the next order, and what was revealed later. Nothing is fitted here.
python -m scripts.netv2_evidence.evidence OWN HUMAN STREAMS LIST.txt BOT_NAME OUT.jsonl.gz [DEVICE] [TRUTH.json]
LIST: file names. Our own games: BOT_NAME = seat, TRUTH.json (truth.js) = their real teams."""
import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, evaluate
from scripts.netv2_ledger.extplayer import SERVER_ONLY
from scripts.netv2_ledger.ledger import words
from scripts.netv2_ledger.replies import key, order, to_id

TEAMS, EVERY = 64, 8


def read(path, name):
    """The stream of one game, our seat, the opponent, and [(messages before the request, order, names seen so far)]."""
    stream, focal, foe, jobs, done = [], None, None, [], set()
    if name == "seat":
        name = f"p{int(path.name.split('.')[0][-1]) + 1}"
    log = [m for _, m in json.load(gzip.open(path))]
    for at, m in enumerate(log):
        if m.startswith("ANSWER"):
            if (i := m.rsplit("|", 1)[-1]) in done:
                continue
            done.add(i)
            after = [x for later in log[at + 1:at + 12] if not later.startswith("ANSWER") for x in later.split("\n")[1:]]
            if focal is not None:
                seen = {to_id(p[2].split(": ", 1)[1]) for y in stream for x in y.split("\n") if len(p := x.split("|")) > 2 and p[1] in ("switch", "drag") and p[2].startswith(f"p{2 - focal}")}
                jobs.append((len(stream), order(after, 1 - focal), seen))
            continue
        lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
        for p in (x.split("|") for x in lines):
            if len(p) > 3 and p[1] == "player" and p[3]:
                if p[3] == name:
                    focal = int(p[2][1]) - 1
                else:
                    foe = p[3]
        if lines:
            stream.append("\n".join(lines))
    return stream, focal, name, foe, jobs


def main():
    device = sys.argv[7] if len(sys.argv) > 7 else "cpu"
    nets = [load(Path(p), device).eval() for p in sys.argv[1:3]]
    real = json.loads(Path(sys.argv[8]).read_text()) if len(sys.argv) > 8 else {}
    info = Counter()
    with gzip.open(sys.argv[6], "xt") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, False, True)

        def ask(worlds, want, fold=None):
            """(number of world, 2 networks): probability of `want`, and the number of different legal orders; nan where the world could not be made. `fold`: names already seen; the others are one 'new'."""
            p, n = np.full((len(worlds), 2), np.nan), np.full(len(worlds), np.nan)
            good = [i for i, w in enumerate(worlds) if w.get("sampled") and w.get("obs")]
            for b in range(0, len(good), 512):
                part = good[b:b + 512]
                for j, net in enumerate(nets):
                    for i, (legal, q, _) in zip(part, evaluate(net, host, [worlds[i]["obs"] for i in part], device, 1.0), strict=True):
                        keys = [key(worlds[i]["names"][a]) for a in legal]
                        if fold is not None:
                            keys = [("switch", "new", False) if k and k[0] == "switch" and k[1] not in fold[i] else k for k in keys]
                        p[i, j], n[i] = sum(x for x, k in zip(q, keys) if k == want[i]), len(set(keys))
            return p, n

        for file in Path(sys.argv[4]).read_text().split():
            stream, focal, name, foe, jobs = read(Path(sys.argv[3]) / file, sys.argv[5])
            roots = host.call("ext", batch=[{"id": f"t{i}", "stream": stream[:n], "focal": focal, "username": name} for i, (n, *_) in enumerate(jobs)] + [{"id": "end", "stream": stream, "focal": focal, "username": name}])
            ok = {r["id"]: r for r in roots if "error" not in r}
            shown = {r["id"]: r["mons"] for r in host.call("revealed", batch=[{"id": i} for i in ok]) if "error" not in r}
            good = [i for i in range(len(jobs)) if f"t{i}" in ok and f"t{i}" in shown and ok[f"t{i}"]["move"] and jobs[i][1] is not None]
            info.update(games=1, requests=len(jobs), usable=len(good))
            for at in good[3::EVERY]:
                made = host.call("world", batch=[{"id": f"w{k}", "root": f"t{at}", "seed": words(91, at, k, 0), "worldSeed": words(91, at, k, 1), "named": True, "look": True, "team": True} for k in range(TEAMS)])
                teams = [w.get("team") for w in made]
                if sum(t is not None for t in teams) < TEAMS / 2:
                    info["positions without teams"] += 1
                    continue
                made, teams = [w for w, t in zip(made, teams) if t], [t for t in teams if t]
                (_, want, seen) = jobs[at]
                want = ("switch", "new", False) if want[0] == "switch" and want[1] not in seen else want
                nxt, legal = ask(made, [want] * len(made), [seen] * len(made))
                past = [i for i in good if i < at]
                old = host.call("world", batch=[{"id": f"o{i}:{k}", "root": f"t{i}", "seed": words(92, at, i, 0), "worldSeed": words(92, at, i, 1), "named": True, "look": True, "team": t} for i in past for k, t in enumerate(teams)])
                info.update("earlier world: " + (w.get("error") or w.get("reason", "?"))[:80] for w in old if not w.get("sampled"))
                was, options = ask(old, [jobs[i][1] for i in past for _ in teams])
                later = {}  # what became known after this request: the first value seen
                now = {m["key"]: m for m in shown[f"t{at}"]}
                for i in [*(f"t{i}" for i in range(at + 1, len(jobs))), "end"]:
                    for m in shown.get(i, ()):
                        x = later.setdefault(m["key"], {"moves": [], "new": m["key"] not in now})
                        x["moves"] = sorted({*x["moves"], *m["moves"]} - set(now.get(m["key"], {"moves": ()})["moves"]))
                        for c in ("item", "ability", "tera"):
                            if m[c] is not None and (m["key"] not in now or now[m["key"]][c] is None):
                                x.setdefault(c, m[c])
                print(json.dumps({"file": file, "foe": foe, "turn": ok[f"t{at}"]["turn"], "order": want, "next": nxt.round(5).tolist(), "legal": legal.tolist(), "past": [jobs[i][1] for i in past],
                                  "likely": was.reshape(len(past), len(teams), 2).round(5).tolist(), "options": options.reshape(len(past), len(teams)).tolist(), "later": later, "seen": sorted(now), "shown": {k: m["moves"] for k, m in now.items()},
                                  "real": {k: real[file][k] for k in sorted(now) if k in real[file]} if real else None,
                                  "teams": [[[x["key"], [to_id(m) for m in x["set"]["moves"]], to_id(x["set"]["item"] or ""), to_id(x["set"]["ability"]), to_id(x["set"]["teraType"] or "")] for x in t] for t in teams]}), file=out, flush=True)
                info["positions"] += 1
            host.call("eforget", batch=[{"id": i} for i in ok])
        print(dict(info))
        proc.stdin.close()


if __name__ == "__main__":
    main()
