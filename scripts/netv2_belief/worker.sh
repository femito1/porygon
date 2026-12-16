#!/usr/bin/env bash
# worker.sh DIR PILOT WORKERS DEVICE : shards 0..39 of PREREG.md
ulimit -Su hard; D=$1 P=$2 N=$3 DEV=$4; G=/vol/bitbucket/fr1226/gloria; cd "$D/code" || exit 1; mkdir -p "$D"/{claims,done,log}
export PYTHONPATH=$D/code/src:$D/code PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work() { for k in $(seq 0 39); do
    [ -e "$D/STOP" ] && return
    mkdir "$D/claims/$k" 2>/dev/null || continue
    if nice -n 5 "$G/.venv/bin/python" -m scripts.netv2_ledger.belief --net "$P/net.pt" --pilot "$P" --shard "$k" --device "$DEV" --out "$D/claims/$k/out.jsonl" 2> "$D/log/$k.err" < /dev/null; then mv "$D/claims/$k/out.jsonl" "$D/done/$k.jsonl"
    else echo "$(date -uIs) $(hostname -s) shard $k failed: $(tail -1 "$D/log/$k.err" | cut -c1-200)" >> "$D/problems.txt"; return; fi
  done; }
for _ in $(seq "$N"); do work & sleep 2; done; wait
