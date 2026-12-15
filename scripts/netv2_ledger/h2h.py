"""Raw network against raw network, seat-swapped pairs on shared teams and battle seeds, temperature 0.5."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.honest import SEATS, evaluate
from scripts.netv2_ledger.ledger import Host, rng, words


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    nets = [load(a.candidate), load(a.base)]
    assert getattr(nets[0], "own_tera_visible", False) == getattr(nets[1], "own_tera_visible", False)
    with a.out.open("x") as out, subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = Host(proc, bool(getattr(nets[0], "own_tera_visible", False)))
        for start in range(a.offset, a.offset + a.pairs, a.batch):
            ids = [f"{p}:{c}" for p in range(start, min(a.offset + a.pairs, start + a.batch)) for c in (0, 1)]  # c = candidate's seat
            step = 0
            states = host.call("new", batch=[{"id": i, "seed": words(a.seed, 0, int(i.split(":")[0]), 3),
                                              "teamSeeds": [words(a.seed, 0, int(i.split(":")[0]), 1), words(a.seed, 0, int(i.split(":")[0]), 2)]} for i in ids])
            while states:
                for s in states:
                    if "error" in s:
                        print(json.dumps({"kind": "error", **s}), file=out, flush=True)
                    elif "terminal" in s:
                        c = int(s["id"].split(":")[1])
                        z = .5 if not s["terminal"] or s["winner"] not in SEATS else float(s["winner"] == SEATS[c])
                        print(json.dumps({"kind": "game", "id": s["id"], "turn": s["turn"], "score": z}), file=out, flush=True)
                states = [s for s in states if "decisions" in s]
                if not states:
                    break
                flat = [(s["id"], d["side"], d["obs"]) for s in states for d in s["decisions"]]
                choices = {}
                for which in (0, 1):
                    rows = [(i, side, o) for i, side, o in flat if (side == int(i.split(":")[1])) == (which == 0)]
                    if rows:
                        for (i, side, _), ev in zip(rows, evaluate(nets[which], host, [o for *_, o in rows], "cpu", 0.5), strict=True):
                            # the same uniform for a physical seat at the same request in both games of a pair
                            u = rng(a.seed, 1, int(i.split(":")[0]), side, step).random()
                            choices.setdefault(i, []).append({"side": side, "action": int(ev[0][min(np.searchsorted(np.cumsum(ev[1]), u), len(ev[0]) - 1)])})
                states = host.call("step", batch=[{"id": i, "choices": sorted(c, key=lambda x: x["side"])} for i, c in choices.items()])
                step += 1


if __name__ == "__main__":
    main()
