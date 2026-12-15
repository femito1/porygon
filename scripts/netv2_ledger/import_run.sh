#!/usr/bin/env bash
set -euo pipefail
ulimit -Su hard
D=$1; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/import.XXXX); cp net.pt "$S/"; cd code
echo RUNNING > "$D/STATUS"; pids=()
for k in 0 1 2 3; do
  "$PY" -m scripts.netv2_ledger.honest --net "$S/net.pt" --seed $((8266210 + k)) --pairs 40 --import --out "$S/import$k.jsonl" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
gzip -nk "$S"/import?.jsonl; cp "$S"/import?.jsonl.gz "$D/"
"$PY" scripts/netv2_ledger/oracle_analyse.py "$S"/import?.jsonl > "$D/import.json"
echo COMPLETE > "$D/STATUS"
