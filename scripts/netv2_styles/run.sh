#!/usr/bin/env bash
# run.sh DIR SET WORKERS : lists/SET-K.txt -> SET/K.jsonl.gz ; never in an allocation that trains a network
ulimit -Su hard; V=${1:?} S=${2:?}; P=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $P/common.sh; cd "$V/code"
export PYTHONPATH=$V/code/src:$V/code OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1; mkdir -p "$V/claims/$S" "$V/$S"
work() { for l in "$V"/lists/$S-*.txt; do k=$(basename "$l" .txt); mkdir "$V/claims/$S/$k" 2>/dev/null || continue
  nice -n 10 "$PORYGON_PYTHON" -m scripts.netv2_styles.collect $P/net.pt $P/P4.pt $P/live/streams "$l" femito-porygon "$V/claims/$S/$k/out.gz" "${DEVICE:-cuda}" > "$V/log/$k.out" 2> "$V/log/$k.err" \
    && mv "$V/claims/$S/$k/out.gz" "$V/$S/$k.jsonl.gz" || echo "$k failed" >> "$V/problems.txt"; done; }
for _ in $(seq "$3"); do work & sleep 5; done; wait
