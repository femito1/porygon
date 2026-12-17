"""Which scored positions of EVIDENCE had their own order among the past ones, because one order was given to two requests (audits/R56-styles.md)? Writes the parts again without them.
python -m scripts.netv2_evidence.doubled PARTS STREAMS BOT_NAME OUT"""
import glob
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.netv2_evidence.evidence import EVERY
from scripts.netv2_ledger.deep import PackedHost
from scripts.netv2_styles.collect import read, read_all

with subprocess.Popen([os.environ["PORYGON_NODE"], str(Path(__file__).parents[1] / "netv2_ledger" / "host.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
    host, n, bad, lost = PackedHost(proc, False, True), 0, 0, 0
    for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl.gz")):
        rows = [json.loads(x) for x in gzip.open(f, "rt")]
        with gzip.open(Path(sys.argv[4]) / Path(f).name, "xt") as out:
            for file in dict.fromkeys(r["file"] for r in rows):
                path = Path(sys.argv[2]) / file
                stream, focal, name, _, jobs = read_all(path, sys.argv[3])
                clean = read(path, sys.argv[3])[4]
                roots = host.call("ext", batch=[{"id": f"t{i}", "stream": stream[:m], "focal": focal, "username": name} for i, (m, *_) in enumerate(jobs)])
                ok = {r["id"]: r for r in roots if "error" not in r}
                good = [i for i in range(len(jobs)) if f"t{i}" in ok and ok[f"t{i}"]["move"] and jobs[i][1] is not None]
                at = {k: i for k, i in enumerate(good)}
                for r in (r for r in rows if r["file"] == file):
                    i = at[len(r["past"])]
                    n += 1
                    if ok[f"t{i}"]["turn"] != r["turn"]:
                        lost += 1
                    # wrong if this request's order belongs to a later one, or the one just before carries this very order
                    if clean[i][1] is None or any(clean[j][1] is None for j in good if j < i and all(jobs[k][1] is None or clean[k][1] is None for k in range(j, i))):
                        bad += 1
                        continue
                    print(json.dumps(r), file=out)
                host.call("eforget", batch=[{"id": i} for i in ok])
    print(n, "positions,", bad, "with a doubled order,", lost, "not matched")
    proc.stdin.close()
