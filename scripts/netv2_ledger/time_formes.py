"""python -m scripts.netv2_ledger.time_formes POSITIONS NET P4 OUT.jsonl : seconds of each decision of the FREE and the MIX search (the settings of FPFREE and FPMIX), one player, one GPU.
Run it from the code folder whose loader is to be timed; the positions come from time_formes.js and are the same for both folders."""
import json
import sys
import time
from pathlib import Path

import torch
from porygon.v2.model import load
from scripts.netv2_ledger.deepplayer import DeepSearcher

positions, net, other, out = sys.argv[1:]
net = load(Path(net), "cuda").eval()
SETTINGS = {"FREE": {"min_prob": 0.0, "tau": 0.0}, "MIX": {"min_prob": 0.01, "tau": 0.01}}
rows = [json.loads(line) for line in open(positions)]
with open(out, "w") as f:
    for name, extra in SETTINGS.items():
        s = DeepSearcher(net, weights=[.125] * 8, worlds=64, chunk=64, seconds=300, device="cuda", first=1.0, later=1.0, other=other, **extra)
        for i, p in enumerate(rows):
            if i == 0:  # warm-up, not recorded
                s.decide(p["stream"], p["focal"], f"p{p['focal'] + 1}")
            before, t = dict(s.stats), time.monotonic()
            choice = s.decide(p["stream"], p["focal"], f"p{p['focal'] + 1}")
            torch.cuda.synchronize()
            f.write(json.dumps({"arm": name, "i": i, "kind": p["kind"], "active": p["active"], "turn": p["turn"], "seconds": round(time.monotonic() - t, 3), "choice": choice,
                                **{k: s.stats[k] - before[k] for k in ("searched", "fallbacks", "cut_short", "worlds")}}) + "\n")
            f.flush()
        print(name, dict(s.why), flush=True)
