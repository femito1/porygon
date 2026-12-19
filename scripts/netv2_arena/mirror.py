"""The control for where.py: games of our raw network against a copy of itself, written like values.py. There V should be right and no group of positions should lose anything;
what a group loses here is an error of V or of the measurement, not something that the arena's opponents do better.
python -m scripts.netv2_arena.mirror NET GAMES SEED OUT.jsonl [FOE_NET FOE_TEMPERATURE]"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from porygon.v2.model import load
from scripts.netv2_ledger.deep import SEATS, PackedHost, evaluate_by
from scripts.netv2_ledger.ledger import rng, words


def main():
    torch.set_num_threads(1)
    net, games, seed, out = load(Path(sys.argv[1]), "cpu").eval(), int(sys.argv[2]), int(sys.argv[3]), open(sys.argv[4], "x")
    foe, heat = (load(Path(sys.argv[5]), "cpu").eval(), float(sys.argv[6])) if len(sys.argv) > 5 else (net, 0.5)
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), "scripts/netv2_ledger/host.js"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        for b in range(0, games, 8):
            ids = [str(n) for n in range(b, min(games, b + 8))]
            gens, rows, seen = {i: rng(seed, 1, int(i)) for i in ids}, {i: [] for i in ids}, {i: [] for i in ids}
            states = host.call("new", batch=[{"id": i, "seed": words(seed, 0, int(i), 3), "teamSeeds": [words(seed, 0, int(i), 1), words(seed, 0, int(i), 2)]} for i in ids])
            while states:
                for s in states:
                    if "terminal" in s and s["terminal"]:
                        i, seat = s["id"], int(s["id"]) % 2
                        won = .5 if s["winner"] not in SEATS else float(s["winner"] == SEATS[seat])
                        print(json.dumps({"battle": f"mirror-{seed}-{i}", "time": 0, "arm": "raw", "foe": "copy" if foe is net else "other net", "won": won, "seat": seat, "asked": len(rows[i]), "rows": rows[i], "events": seen[i]}), file=out, flush=True)
                    elif "decisions" not in s:
                        print("lost", s, file=sys.stderr)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                ours = [s["id"] for s in states if any(d["side"] == int(s["id"]) % 2 for d in s["decisions"])]
                for r in host.call("stream", batch=[{"id": i, "focal": int(i) % 2} for i in ours]) if ours else []:
                    seen[r["id"]] = r["stream"]
                flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
                theirs = [int(side != int(i) % 2) for i, side, _ in flat]
                found = evaluate_by([net, foe], theirs, host, [o for *_, o in flat], "cpu", 1.0)
                chosen, mine = {}, []
                for (i, side, _), other, (legal, p, v) in zip(flat, theirs, found, strict=True):
                    q = p ** (1 / (heat if other else 0.5))
                    q /= q.sum()
                    chosen.setdefault(i, {})[side] = x = int(gens[i].choice(legal, p=q))
                    if not other:
                        mine.append((i, x, v, float(q.max())))
                roots = {r["id"]: r for r in host.call("ext", batch=[{"id": f"x{i}", "stream": seen[i], "focal": int(i) % 2, "username": SEATS[int(i) % 2]} for i, *_ in mine])} if mine else {}
                names = {r["id"]: r["choice"] for r in host.call("echoice", batch=[{"id": f"x{i}", "action": x} for i, x, *_ in mine])} if mine else {}
                for i, _, v, top in mine:
                    r = roots[f"x{i}"]
                    rows[i].append({"at": len(seen[i]), "turn": r["turn"], "move": r["move"], "choice": names[f"x{i}"], "v": round(v, 4), "top": round(top, 3)})
                host.call("eforget", batch=[{"id": f"x{i}"} for i, *_ in mine]) if mine else None
                states = host.call("step", batch=[{"id": i, "choices": [{"side": d, "action": x} for d, x in sorted(c.items())]} for i, c in chosen.items()])
        proc.stdin.close()


if __name__ == "__main__":
    main()
