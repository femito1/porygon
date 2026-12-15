#!/usr/bin/env bash
# bash nv_run.sh DIR : NOISE and VALUEFIT (NOISE-VALUEFIT-PREREG.md), after WORLDS has finished; at most 8 workers at once
set -euo pipefail
ulimit -Su hard
D=$(realpath "$1"); G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python; W=/vol/bitbucket/fr1226/porygon-ws-netv2/council/worlds-20261215
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
echo WAITING > "$D/STATUS"
# WORLDS must be finished and none of its workers alive (its scratch is /tmp/worlds.*)
until grep -qs 'COMPLETE\|FAILED' "$W/STATUS" && ! pgrep -u "$USER" -f '/tmp/worlds\.' > /dev/null; do sleep 120; done
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/nv.XXXX); cp net.pt "$S/"; cd code
declare -A NAME=()
pids=()
launch() { local name=$1; shift; while (( $(jobs -rp | wc -l) >= 8 )); do sleep 5; done; "$@" & pids+=($!); NAME[$!]=$name; }
reap() { local p; for p in "${pids[@]}"; do wait "$p" || { echo "worker ${NAME[$p]} failed" >> "$D/problems.txt"; return 1; }; done; pids=(); }
echo DATA > "$D/STATUS"
for salt in 0 1; do
  launch relabel$salt bash -c "\"$PY\" -m scripts.netv2_ledger.labels --net \"$S/net.pt\" --seed 8266417 --games 100 --salt $salt --out \"$S/labels7-salt$salt.npz\" > \"$D/relabel$salt.log\" 2>&1"
done
relabels=("${pids[@]}"); pids=()
for k in 0 1 2 3 4 5 6 7; do
  launch dataS$k "$PY" -m scripts.netv2_ledger.honest --net "$S/net.pt" --seed $((8266900 + k)) --pairs 50 --dump "$S/dumpS$k.npz" --out "$S/dataS$k.jsonl"
  launch dataR$k "$PY" -m scripts.netv2_ledger.honest --net "$S/net.pt" --seed $((8266900 + k)) --pairs 50 --no-search --dump "$S/dumpR$k.npz" --out "$S/dataR$k.jsonl"
done
reap
mkdir -p "$D/data"; for f in "$S"/data[SR]?.jsonl; do gzip -nc "$f" > "$D/data/$(basename "$f").gz"; done
"$PY" scripts/netv2_ledger/check_complete.py "$D/data" dataS 8 50 8266900 > "$D/data-S.check"
"$PY" scripts/netv2_ledger/check_complete.py "$D/data" dataR 8 50 8266900 > "$D/data-R.check"
echo FITTING > "$D/STATUS"
"$PY" -m scripts.netv2_ledger.value_fit --net "$S/net.pt" --dumps "$S"/dumpS?.npz --score-dumps "$S"/dumpR?.npz --out "$S/fits.pt" > "$D/fit-S.log" 2>&1
"$PY" -m scripts.netv2_ledger.value_fit --net "$S/net.pt" --dumps "$S"/dumpR?.npz --score-dumps "$S"/dumpS?.npz --out "$S/fitr.pt" > "$D/fit-R.log" 2>&1
cp "$S/fits.pt" "$S/fitr.pt" "$D/"
cp "$S/net.pt" "$S/orig.pt"
echo TESTING > "$D/STATUS"
for k in $(seq 0 15); do
  for arm in orig fits fitr; do
    launch $arm$k "$PY" -m scripts.netv2_ledger.honest --net "$S/$arm.pt" --seed $((8266800 + k)) --pairs 40 --out "$S/$arm$k.jsonl"
  done
done
reap
pids=("${relabels[@]}"); reap
for arm in orig fits fitr; do
  for k in $(seq 0 15); do gzip -nc "$S/$arm$k.jsonl" > "$D/$arm$k.jsonl.gz"; done
  "$PY" scripts/netv2_ledger/check_complete.py "$D" $arm 16 40 8266800 > "$D/$arm.check"
  "$PY" scripts/netv2_ledger/oracle_analyse.py "$S/$arm"{0..15}.jsonl > "$D/$arm-stats.json"
  SHARDS=16 "$PY" scripts/netv2_ledger/compare.py "$D:$arm" > "$D/$arm.json"
  # partial share: decisions with a menu in which some candidate went unscored, over all decisions with a menu
  "$PY" -c 'import json, sys; g = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; g = [r for r in g if r["kind"] == "game"]
m = sum(r["menued"] for r in g); print(json.dumps({"partial": sum(r["partial"] for r in g), "menued": m, "share": sum(r["partial"] for r in g) / max(m, 1)}))' \
    "$S/$arm"{0..15}.jsonl > "$D/$arm-partial.json"
done
SHARDS=16 "$PY" scripts/netv2_ledger/compare.py "$D:fits" "$D:orig" > "$D/fits-vs-orig.json"
SHARDS=16 "$PY" scripts/netv2_ledger/compare.py "$D:fits" "$D:fitr" > "$D/fits-vs-fitr.json"
cp "$S"/labels7-salt?.npz "$D/"
"$PY" -m scripts.netv2_ledger.noise_check "$S/labels7-salt0.npz" "$S/labels7-salt1.npz" > "$D/noise.json"
rm -rf "$S"
echo COMPLETE > "$D/STATUS"
