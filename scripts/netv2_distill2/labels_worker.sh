#!/usr/bin/env bash
# labels_worker.sh DIR WORKERS [WAIT_DIR WAIT_N] : label shards 0..339 of PREREG.md on this node's graphics card; first waits until WAIT_DIR holds WAIT_N files.
# A shard that fails twice is handed back; a worker stops after 3 such shards in a row. DIR/STOP ends it after the running shards.
ulimit -Su hard; D=$1 N=$2; G=/vol/bitbucket/fr1226/gloria; HOST=$(hostname -s)
if [ -n "${3:-}" ]; then until [ "$(ls "$3" | wc -l)" -ge "$4" ]; do sleep 60; done; fi
cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 || { echo "$HOST bad registration" >> "$D/problems.txt"; exit 1; }
export PYTHONPATH=$D/code/src:$D/code PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code; mkdir -p "$D"/{claims,labels,log}
one() { rm -f "$D/claims/${1:?}/out.npz"
  nice -n 10 "$G/.venv/bin/python" -m scripts.netv2_ledger.deeplabels --net "$D/net.pt" --seed $((8311000 + $1)) --games 30 --device cuda --out "$D/claims/$1/out.npz" > "$D/log/$1.log" 2>&1 < /dev/null &&
    mv "$D/claims/$1/out.npz" "$D/labels/$1.npz"; }
work() { local k bad=0
  for k in $(seq 339 -1 320) $(seq 0 319); do  # the held-out shards first
    [ -e "$D/STOP" ] && return
    [ -e "$D/labels/$k.npz" ] && continue
    mkdir "$D/claims/$k" 2>/dev/null || continue
    echo "$HOST $(date -uIs)" > "$D/claims/$k/who"
    if one "$k" || { sleep 60; one "$k"; }; then bad=0; continue; fi
    echo "$(date -uIs) $HOST shard $k failed: $(tail -1 "$D/log/$k.log" | cut -c1-200)" >> "$D/problems.txt"; rm -r "${D:?}/claims/${k:?}"; ((++bad >= 3)) && return
  done; }
for _ in $(seq "$N"); do work & sleep 2; done; wait
