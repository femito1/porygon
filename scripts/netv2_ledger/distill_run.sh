#!/usr/bin/env bash
# After labels_run.sh: three fine-tunes, then the three registered head-to-heads. bash distill_run.sh DIR
set -euo pipefail
ulimit -Su hard
D=$1; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
until grep -q 'LABELLED\|FAILED' "$D/STATUS"; do sleep 60; done
grep -q LABELLED "$D/STATUS"
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 UV_THREADPOOL_SIZE=1
cd "$D/code"; S=$(mktemp -d /tmp/distill.XXXX); cp "$D/net.pt" "$S/"
echo TRAINING > "$D/STATUS"; pids=()
for arm in "primary 0.02" "soft 0.05" "control 1e9"; do set -- $arm
  "$PY" -m scripts.netv2_ledger.distill --net "$S/net.pt" --labels "$D"/labels/labels{0,1,2,3,4,5,6,7}.npz --beta $2 --out "$S/$1.pt" > "$D/train-$1.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cp "$S"/{primary,soft,control}.pt "$D/"
echo PLAYING > "$D/STATUS"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; pids=()
for arm in "primary 8266500" "soft 8266501" "control 8266502"; do set -- $arm
  for k in 0 1; do
    "$PY" -m scripts.netv2_ledger.h2h --candidate "$S/$1.pt" --base "$S/net.pt" --seed $2 --pairs 500 --offset $((500 * k)) --out "$S/h2h-$1-$k.jsonl" --batch 64 & pids+=($!)
  done
done
for p in "${pids[@]}"; do wait "$p"; done
for arm in primary soft control; do
  gzip -nk "$S"/h2h-$arm-?.jsonl; cp "$S"/h2h-$arm-?.jsonl.gz "$D/"
  "$PY" scripts/netv2_ledger/oracle_analyse.py "$S"/h2h-$arm-?.jsonl > "$D/h2h-$arm.json" || true
done
echo COMPLETE > "$D/STATUS"
