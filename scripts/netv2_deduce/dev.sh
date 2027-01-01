#!/usr/bin/env bash
# dev.sh CODE OUT SEED GAMES PROCESSES : the measurement, half of the games SIGHT against itself, half against the human-imitation network P3. Results on the machine's own disk first.
ulimit -Su hard; D=/homes/fr1226/porygon-runs/deduce; C=$D/$1 O=$D/$2 SEED=$3 N=$4 K=$5; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$C/src:$C"
T=$(mktemp -d /tmp/deduce.XXXX); cd "$C" || exit 1; mkdir -p "$O"; n=$((N / (2 * K)))
for k in $(seq 0 $((K - 1))); do ( for f in net P3; do [ $f = net ] && s=$((SEED + k)) || s=$((SEED + 500 + k)); "$PY" -m scripts.netv2_deduce.measure --net $D/net.pt --foe $D/$f.pt --seed $s --games $n --batch 25 --device cuda --out $T/$f-$k.jsonl 2> $T/$f-$k.err < /dev/null; done ) & done; wait
cp $T/*.jsonl $T/*.err "$O"/ && rm -r "$T"; echo "$(date -u +%FT%TZ) played: $(cat "$O"/*.jsonl | grep -c '"kind": "game"') games"; tail -qn 2 "$O"/*.err | head
