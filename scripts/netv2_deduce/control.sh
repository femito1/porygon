#!/usr/bin/env bash
# control.sh CODE OUT SHARD... : shards of MOVES' usual search once more, with this program and without --deduce; the records must be the same
ulimit -Su hard; D=/homes/fr1226/porygon-runs/deduce; C=$D/$1 O=$D/$2; shift 2; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; M=/homes/fr1226/porygon-runs/moves
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$C/src:$C"
mkdir -p "$O"; cd "$C" || exit 1
for s in "$@"; do ( read -r name _ seed pairs rest < <(grep -h "^$s deep " $M/tasks-front.txt); "$PY" -m scripts.netv2_ledger.deep --net $D/net.pt --seed $seed --pairs $pairs $rest --device cuda --out "$O/$s.jsonl" 2> "$O/$s.err" < /dev/null ) & done; wait
"$PY" - "$O" $M/done "$@" <<'P'
import gzip, json, sys
for s in sys.argv[3:]:
    a = [json.loads(x) for x in open(f"{sys.argv[1]}/{s}.jsonl")]; b = [json.loads(x) for x in gzip.open(f"{sys.argv[2]}/{s}.jsonl.gz", "rt")]
    a, b = ([{k: v for k, v in x.items() if k not in ("seconds", "node", "host")} for x in r if x["kind"] != "config"] for r in (a, b))
    same = sum(x == y for x, y in zip(a, b)); games = [(x["id"], x["score"]) for x in a if x["kind"] == "game"] == [(x["id"], x["score"]) for x in b if x["kind"] == "game"]
    print(s, "SAME" if a == b else "DIFFERENT", f"{same} of {len(a)} and {len(b)} records; results of the games the same: {games}; first difference at {next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)}")
P
