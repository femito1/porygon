#!/usr/bin/env bash
# One step of the data-host job: bash luck_run.sh DIR
set -euo pipefail
ulimit -Su "$(ulimit -Hu)"
D=$1; P=/vol/bitbucket/fr1226/porygon-ws-fastenv; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256; echo SMOKE > STATUS
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS="$P/ps-2026-11" PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=$(mktemp -d /tmp/luck.XXXX); cp net.pt "$S/"; cd code
time "$PY" -m scripts.netv2_ledger.luck --net "$S/net.pt" --seed 8266100 --roots 4 --playouts 3 --out "$S/smoke.jsonl"
"$PY" -m scripts.netv2_ledger.luck_analyse "$S/smoke.jsonl" --boot 200 > "$D/SMOKE.json"
echo RUNNING > "$D/STATUS"; pids=()
for k in 0 1 2 3; do
  "$PY" -m scripts.netv2_ledger.luck --net "$S/net.pt" --seed $((8266110 + k)) --roots 40 --out "$S/s$k.jsonl" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
gzip -nk "$S"/s?.jsonl; cp "$S"/s?.jsonl.gz "$D/"
"$PY" -m scripts.netv2_ledger.luck_analyse "$S"/s?.jsonl > "$D/VERDICT.json.tmp"; mv "$D/VERDICT.json.tmp" "$D/VERDICT.json"
echo COMPLETE > "$D/STATUS"
