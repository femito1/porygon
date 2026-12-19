"""Our network's win probability at every decision of the recorded arena games, with what happened up to the next one: the raw material for "where do we lose games".
All games, won and lost: in lost games alone every number falls, whatever caused it. python -m scripts.netv2_arena.values NET STREAMS RESULTS.jsonl BOT_NAME OUT.jsonl [PART OF]"""
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, evaluate
from scripts.netv2_ledger.extplayer import SERVER_ONLY


def main():
    torch.set_num_threads(1)
    net, name, out = load(Path(sys.argv[1]), "cpu").eval(), sys.argv[4], open(sys.argv[5], "x")
    part, of = (int(x) for x in sys.argv[6:8]) if len(sys.argv) > 6 else (0, 1)
    results = {r["battle"]: r for r in map(json.loads, open(sys.argv[3]))}
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), "scripts/netv2_ledger/host.js"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = PackedHost(proc, bool(getattr(net, "own_tera_visible", False)), True)
        for f in sorted(Path(sys.argv[2]).glob("*.json.gz"))[part::of]:
            r = results.get(f.name.split(".")[0])
            if r is None:
                continue
            log, stream, focal, jobs, asked = [m for _, m in json.load(gzip.open(f))], [], None, [], set()
            for m in log:
                if m.startswith("ANSWER"):
                    choice, _, rqid = m.rpartition("|")
                    if focal is None or rqid in asked:  # a second answer to the same request
                        continue
                    asked.add(rqid)
                    jobs.append((len(stream), choice.removeprefix("ANSWER /choose ")))
                    continue
                lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
                for x in lines:
                    p = x.split("|")
                    if len(p) > 3 and p[1] == "player" and p[3] == name:
                        focal = int(p[2][1]) - 1
                if lines:
                    stream.append("\n".join(lines))
            rows = []
            for b in range(0, len(jobs), 16):
                batch = [{"id": f"g{k}", "stream": stream[:jobs[k][0]], "focal": focal, "username": name} for k in range(b, min(len(jobs), b + 16))]
                roots = host.call("ext", batch=batch)
                good = [x for x in roots if "error" not in x]
                by = dict(zip((x["id"] for x in good), evaluate(net, host, [x["obs"] for x in good], "cpu", 0.5) if good else [], strict=True))
                for x in roots:
                    k = int(x["id"][1:])
                    if x["id"] in by:
                        _, p, v = by[x["id"]]
                        rows.append({"at": jobs[k][0], "turn": x["turn"], "move": x["move"], "choice": jobs[k][1], "v": round(v, 4), "top": round(float(np.max(p)), 3)})
                host.call("eforget", batch=[{"id": x["id"]} for x in batch])
            print(json.dumps({"battle": r["battle"], "time": r["time"], "arm": r.get("arm"), "foe": r["opponent"], "won": {"win": 1, "loss": 0}.get(r["outcome"], .5), "seat": focal, "asked": len(jobs), "rows": rows, "events": stream}), file=out, flush=True)
        proc.stdin.close()


if __name__ == "__main__":
    main()
