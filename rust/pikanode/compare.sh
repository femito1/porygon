# compare.sh REPO NET OUT "ARGS": the same searched games with Showdown and with the Rust simulator (deep.py --fast) must give the same numbers
ulimit -Su hard; G=/vol/bitbucket/fr1226/gloria; REPO=$1; NET=$2; O=$3; mkdir -p $O; hostname
export PYTHONPATH=$REPO/src:$REPO PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRACE=1
cd $REPO; for f in "--fast" ""; do ( rm -f "$O/c$f.jsonl"; s=$(date +%s); $G/.venv/bin/python -m scripts.netv2_ledger.deep --net $NET --seed 999301 --pairs 2 $4 $f --device cuda --out "$O/c$f.jsonl" 2> "$O/c$f.err"; echo "deep $4 $f: rc=$? $(( $(date +%s) - s )) s" ) & done; wait
$G/.venv/bin/python - "$O" <<'P'
import json, sys
from collections import Counter
a, b = ({(x["id"], x["turn"], x["replace"]): x for x in map(json.loads, open(f"{sys.argv[1]}/c{f}.jsonl")) if x["kind"] == "root"} for f in ("", "--fast"))
c = Counter()
for k in a:
    c["roots"] += 1
    if k not in b: c["only in Showdown's run"] += 1; continue
    x, y = a[k], b[k]
    if x["prior"] != y["prior"]: c["a different position (after an earlier difference)"] += 1
    elif x["worlds"] != y["worlds"]: c["other number of worlds"] += 1
    else: c["same numbers" if x["q"] == y["q"] else "other numbers"] += 1
print(dict(c))
for f in ("", "--fast"): print(f or "showdown", [x for x in map(json.loads, open(f"{sys.argv[1]}/c{f}.jsonl")) if x["kind"] in ("game", "end", "error")][-3:])
P
sort "$O"/c*.err | uniq -c | sort -rn | head -12
