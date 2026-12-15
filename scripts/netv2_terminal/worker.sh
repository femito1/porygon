#!/usr/bin/env bash
# worker.sh DIR WORKERS DEVICE : claims shards of PREREG.md (25 games each) until none is left or DIR/STOP exists. DIR/stage: SHARDS SEED [picks file]
# An interrupted shard keeps its claim: remove claims/K (no done/K.jsonl, no process) to run it again.
D=$1 N=$2 DEV=$3; read -r SHARDS SEED PICKS < "$1/stage" || exit 1; G=/vol/bitbucket/fr1226/gloria; HOST=$(hostname -s); cd "$D/code" || exit 1
export PYTHONPATH=$D/code/src:$D/code PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet REGISTRATION.sha256 || { echo "code differs from the registration"; exit 1; }
mkdir -p "$D"/{claims,done,log}
work() {
  local k try bad=0
  for k in $(seq 0 $((SHARDS - 1))); do
    [ -e "$D/STOP" ] && return
    mkdir "$D/claims/$k" 2>/dev/null || continue
    for try in 1 2; do
      rm -f "$D/claims/${k:?}/out.jsonl"
      if "$G/.venv/bin/python" -m scripts.netv2_ledger.terminal --net "$D/net.pt" --seed $((SEED + k)) --games 25 ${PICKS:+--picks "$D/$PICKS"} --device "$DEV" --out "$D/claims/$k/out.jsonl" 2> "$D/log/$k-$try.err" \
          && tail -1 "$D/claims/$k/out.jsonl" | grep -q '"kind": "end", "errors": 0,' && [ "$(grep -c '"kind": "game"' "$D/claims/$k/out.jsonl")" = 25 ]; then
        mv "$D/claims/$k/out.jsonl" "$D/done/$k.jsonl"; bad=0; break
      fi
      echo "$(date -uIs) $HOST shard $k try $try failed: $(grep -v '^ ' "$D/log/$k-$try.err" | tail -1 | cut -c1-200)" >> "$D/problems.txt"; [ $try = 2 ] && bad=$((bad + 1))
    done
    [ $bad -ge 3 ] && { echo "$(date -uIs) $HOST: a worker stopped after 3 failed shards" >> "$D/problems.txt"; return; }
  done
}
for _ in $(seq "$N"); do work & sleep 2; done; wait
