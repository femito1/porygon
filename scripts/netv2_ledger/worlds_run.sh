#!/usr/bin/env bash
# bash worlds_run.sh DIR : BASE, MINREP and W64 on 640 pairs (WORLDS-PREREG.md), at most 8 processes at once
set -euo pipefail
ulimit -Su hard
D=$1; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/worlds.XXXX); cp net.pt "$S/"; cd code
echo RUNNING > "$D/STATUS"
jobs_list=()
for k in $(seq 0 15); do
  jobs_list+=("w64 $k --universes 64" "base $k" "minrep $k --minrep")
done
run() { local arm=$1 k=$2; shift 2
  "$PY" -m scripts.netv2_ledger.honest --net "$S/net.pt" --seed $((8266700 + k)) --pairs 40 "$@" --out "$S/$arm$k.jsonl" 2> "$S/$arm$k.err"
  gzip -nc "$S/$arm$k.jsonl" > "$D/$arm$k.jsonl.gz"; }
for j in "${jobs_list[@]}"; do
  while (( $(jobs -rp | wc -l) >= 8 )); do wait -n; done
  run $j &
done
wait
for arm in base minrep w64; do
  "$PY" scripts/netv2_ledger/oracle_analyse.py "$S/$arm"{0..15}.jsonl > "$D/$arm.json"
  SHARDS=16 "$PY" scripts/netv2_ledger/compare.py "$D:$arm" "$D:base" > "$D/$arm-vs-base.json"
done
echo COMPLETE > "$D/STATUS"
