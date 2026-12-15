#!/usr/bin/env bash
# bash run.sh DIR N DEVICE : N workers play the 40 shards of PREREG.md
set -uo pipefail
ulimit -Su hard
D=$(realpath "$1"); G=/vol/bitbucket/fr1226/gloria; cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 || exit 1
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
mkdir -p claims done; cd code
work() {
  for k in $(seq 0 39); do
    mkdir "$D/claims/$k" 2>/dev/null || continue
    nice -n 19 "$G/.venv/bin/python" -m scripts.netv2_ledger.honest --net "$D/net.pt" --seed $((8269000 + k)) --pairs 250 --no-search --item-fix --batch 25 --device "$1" --out "$D/claims/$k/out.jsonl" \
      2> "$D/claims/$k/err" < /dev/null && mv "$D/claims/$k/out.jsonl" "$D/done/$k.jsonl"
  done
}
for ((w = 0; w < $2; w++)); do work "$3" & done
wait
