"""What could the opponent have done, and what did it do? (PREREG.md) At every usable move request of a recorded arena game, 8 opposing teams are drawn as in the search; written are the probabilities that
our network and the human clone P4 give to each order of the opponent, per team, and the order that followed. Nothing is fitted here.
python -m scripts.netv2_styles.collect OWN HUMAN STREAMS LIST.txt BOT_NAME OUT.jsonl.gz [DEVICE]"""
import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_evidence.evidence import read as read_all
from scripts.netv2_ledger.deep import PackedHost, evaluate
from scripts.netv2_ledger.ledger import words
from scripts.netv2_ledger.replies import key, order

TEAMS = 8


def read(path, name):
    """evidence.read, but where two answers stand before one order of the opponent, only the later one keeps it."""
    stream, focal, name, foe, jobs = read_all(path, name)
    log, done, after, open_ = [m for _, m in json.load(gzip.open(path))], set(), [], None
    for m in log:  # what came between an answer and the next one
        if m.startswith("ANSWER"):
            if (i := m.rsplit("|", 1)[-1]) in done:
                continue
            done.add(i)
            open_ = []
            after.append(open_)
        elif open_ is not None:
            open_ += m.split("\n")[1:]
    after = after[len(after) - len(jobs):]
    twice = 0
    for i, (at, want, seen) in enumerate(jobs):
        if want is not None and order(after[i], 1 - focal) != want:
            jobs[i], twice = (at, None, seen), twice + 1
    return stream, focal, name, foe, jobs, twice


def main():
    device = sys.argv[7] if len(sys.argv) > 7 else "cpu"
    nets = [load(Path(p), device).eval() for p in sys.argv[1:3]]
    info = Counter()
    with gzip.open(sys.argv[6], "xt") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, False, True)
        for file in Path(sys.argv[4]).read_text().split():
            stream, focal, name, foe, jobs, twice = read(Path(sys.argv[3]) / file, sys.argv[5])
            if not jobs:
                info["games without requests"] += 1
                continue
            roots = host.call("ext", batch=[{"id": f"t{i}", "stream": stream[:n], "focal": focal, "username": name} for i, (n, *_) in enumerate(jobs)])
            ok = {int(r["id"][1:]): r for r in roots if "error" not in r}
            good = [i for i in range(len(jobs)) if i in ok and ok[i]["move"] and jobs[i][1] is not None]
            info.update({"games": 1, "requests": len(jobs), "usable": len(good), "order belongs to a later answer": twice, "no order seen": sum(j[1] is None for j in jobs) - twice})
            made = host.call("world", batch=[{"id": f"w{i}:{k}", "root": f"t{i}", "seed": words(93, at, i, 0), "worldSeed": words(93, at, i, k + 1), "named": True, "look": True} for at, i in enumerate(good) for k in range(TEAMS)])
            fine = [w for w in made if w.get("sampled") and w.get("obs")]
            info.update("world: " + str(w.get("error") or w.get("reason", "nothing to ask"))[:80] for w in made if not (w.get("sampled") and w.get("obs")))
            asked = [evaluate(net, host, [w["obs"] for w in fine], device, 1.0) for net in nets] if fine else [[], []]
            rows = {i: [] for i in good}
            for w, (legal, p, _), (_, q, _) in zip(fine, *asked, strict=True):
                i, sums = int(w["id"][1:].split(":")[0]), {}
                for a, x, y in zip(legal, p, q, strict=True):
                    k = key(w["names"][a])
                    if k is None:
                        info["order without a name"] += 1
                        continue
                    s = sums.setdefault(k, [0., 0.])
                    s[0], s[1] = s[0] + x, s[1] + y
                rows[i].append([["switch", "new", False, *v] if k[0] == "switch" and k[1] not in jobs[i][2] else [*k, *v] for k, (x, y) in sums.items() for v in [(float(f"{x:.4g}"), float(f"{y:.4g}"))]])
            steps = []
            for i in good:
                want = jobs[i][1]  # unseen Pokemon keep one row each, all named "new"
                want = ("switch", "new", False) if want[0] == "switch" and want[1] not in jobs[i][2] else want
                if len(rows[i]) >= TEAMS / 2:
                    steps.append({"at": i, "turn": ok[i]["turn"], "order": want, "teams": rows[i]})
            print(json.dumps({"file": file, "foe": foe, "steps": steps}), file=out, flush=True)
            info["written"] += len(steps)
            host.call("eforget", batch=[{"id": f"t{i}"} for i in ok])
        print(dict(info))
        proc.stdin.close()


if __name__ == "__main__":
    main()
