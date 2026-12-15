#!/usr/bin/env bash
# One step of the data-host job: bash labels_run.sh DIR
set -euo pipefail
ulimit -Su hard
D=$1; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/labels.XXXX); cp net.pt "$S/"; cd code; mkdir -p "$D/labels"
echo COLLECTING > "$D/STATUS"; pids=()
for k in 0 1 2 3 4 5 6 7; do
  "$PY" -m scripts.netv2_ledger.labels --net "$S/net.pt" --seed $((8266410 + k)) --games 100 --out "$S/labels$k.npz" > "$D/labels/log$k.txt" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cp "$S"/labels?.npz "$D/labels/"
echo LABELLED > "$D/STATUS"
