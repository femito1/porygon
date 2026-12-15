#!/usr/bin/env bash
# bash nv_run.sh DIR : NOISE and VALUEFIT (NOISE-VALUEFIT-PREREG.md), after WORLDS finishes; at most 8 processes at once
set -euo pipefail
ulimit -Su hard
D=$1; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python; W=/vol/bitbucket/fr1226/porygon-ws-netv2/council/worlds-20261215
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
echo WAITING > "$D/STATUS"
until grep -qs 'COMPLETE\|FAILED' "$W/STATUS"; do sleep 120; done
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/nv.XXXX); cp net.pt labels7.npz "$S/"; cd code
pool() { while (( $(jobs -rp | wc -l) >= 8 )); do wait -n; done; }
echo DATA > "$D/STATUS"
"$PY" -m scripts.netv2_ledger.labels --net "$S/net.pt" --seed 8266417 --games 100 --salt 1 --out "$S/labels7-salt1.npz" > "$D/relabel.log" 2>&1 &
relabel=$!
data=()
for k in 0 1 2 3 4 5 6 7; do
  pool; "$PY" -m scripts.netv2_ledger.honest --net "$S/net.pt" --seed $((8266900 + k)) --pairs 50 --dump "$S/dumpS$k.npz" --out "$S/dataS$k.jsonl" 2> "$S/dataS$k.err" & data+=($!)
  pool; "$PY" -m scripts.netv2_ledger.honest --net "$S/net.pt" --seed $((8266900 + k)) --pairs 50 --no-search --dump "$S/dumpR$k.npz" --out "$S/dataR$k.jsonl" 2> "$S/dataR$k.err" & data+=($!)
done
for p in "${data[@]}"; do wait "$p"; done   # the relabel may still run
mkdir -p "$D/data"; for f in "$S"/data[SR]?.jsonl; do gzip -nc "$f" > "$D/data/$(basename "$f").gz"; done
echo FITTING > "$D/STATUS"
"$PY" -m scripts.netv2_ledger.value_fit --net "$S/net.pt" --dumps "$S"/dumpS?.npz --out "$S/fits.pt" > "$D/fit-S.log" 2>&1
"$PY" -m scripts.netv2_ledger.value_fit --net "$S/net.pt" --dumps "$S"/dumpR?.npz --out "$S/fitr.pt" > "$D/fit-R.log" 2>&1
cp "$S/fits.pt" "$S/fitr.pt" "$D/"
echo TESTING > "$D/STATUS"
cp "$S/net.pt" "$S/orig.pt"
for k in $(seq 0 15); do
  for arm in orig fits fitr; do
    pool; "$PY" -m scripts.netv2_ledger.honest --net "$S/$arm.pt" --seed $((8266800 + k)) --pairs 40 --out "$S/$arm$k.jsonl" 2> "$S/$arm$k.err" &
  done
done
wait
for arm in orig fits fitr; do
  for k in $(seq 0 15); do gzip -nc "$S/$arm$k.jsonl" > "$D/$arm$k.jsonl.gz"; done
  "$PY" scripts/netv2_ledger/oracle_analyse.py "$S/$arm"{0..15}.jsonl > "$D/$arm.json"
done
SHARDS=16 "$PY" scripts/netv2_ledger/compare.py "$D:fits" "$D:orig" > "$D/fits-vs-orig.json"
SHARDS=16 "$PY" scripts/netv2_ledger/compare.py "$D:fits" "$D:fitr" > "$D/fits-vs-fitr.json"
cp "$S/labels7-salt1.npz" "$D/"
"$PY" -m scripts.netv2_ledger.noise_check "$S/labels7.npz" "$S/labels7-salt1.npz" > "$D/noise.json"
echo COMPLETE > "$D/STATUS"
