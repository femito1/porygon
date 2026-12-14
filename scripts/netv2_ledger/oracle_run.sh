#!/usr/bin/env bash
# One step of the data-host job: bash oracle_run.sh DIR
set -euo pipefail
ulimit -Su "$(ulimit -Hu)"
D=$1; P=/vol/bitbucket/fr1226/porygon-ws-fastenv; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256; echo SMOKE > STATUS
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS="$P/ps-2026-11" PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/oracle.XXXX); cp net.pt "$S/"; cd code
time "$PY" -m scripts.netv2_ledger.oracle --net "$S/net.pt" --seed 8266200 --pairs 2 --batch 2 --universes 4 --out "$S/smoke.jsonl"
"$PY" scripts/netv2_ledger/oracle_analyse.py "$S/smoke.jsonl" > "$D/SMOKE.json"
for arm in own both; do
  echo "RUNNING $arm" > "$D/STATUS"; pids=(); base=8266210; [ $arm = both ] && base=8266220
  for k in 0 1 2 3; do
    "$PY" -m scripts.netv2_ledger.oracle --net "$S/net.pt" --seed $((base + k)) --pairs 40 --universes 16 --leaf $arm --out "$S/$arm$k.jsonl" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  gzip -nk "$S/$arm"?.jsonl; cp "$S/$arm"?.jsonl.gz "$D/"
  "$PY" scripts/netv2_ledger/oracle_analyse.py "$S/$arm"?.jsonl > "$D/$arm.json"
done
echo COMPLETE > "$D/STATUS"
