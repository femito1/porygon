#!/usr/bin/env bash
# match.sh DIR WORKERS : when DIR/student.pt exists, the raw match of PREREG.md: student against parent, 2,000 pairs = 80 shards of 25, seed 8268500 (each shard its own range of pairs).
ulimit -Su hard; D=$1 N=$2; G=/vol/bitbucket/fr1226/gloria; cd "$D/train-code" || exit 1; mkdir -p "$D"/match/{claims,done,log}
export PYTHONPATH=$D/train-code/src:$D/train-code PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -e "$D/student.pt" ]; do sleep 30; done
work() { for k in $(seq 0 79); do
    mkdir "$D/match/claims/$k" 2>/dev/null || continue
    if "$G/.venv/bin/python" -m scripts.netv2_ledger.h2h --candidate "$D/student.pt" --base "$D/net.pt" --seed 8268500 --pairs 25 --offset $((25 * k)) --batch 25 --out "$D/match/claims/$k/out.jsonl" 2> "$D/match/log/$k.err" < /dev/null \
        && [ "$(grep -c '"kind": "game"' "$D/match/claims/$k/out.jsonl")" = 50 ]; then mv "$D/match/claims/$k/out.jsonl" "$D/match/done/$k.jsonl"
    else echo "$(date -uIs) $(hostname -s) match shard $k failed" >> "$D/problems.txt"; return; fi
  done; }
for _ in $(seq "$N"); do work & sleep 1; done; wait
