#!/usr/bin/env bash
# run.sh DIR SET STREAMS NAME WORKERS : lists/SET-K.txt -> parts-SET/K.jsonl.gz
ulimit -Su hard; V=$1 S=$2 F=$3 N=$4; . /vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot/common.sh; cd "$V/code"
export PYTHONPATH=$V/code/src:$V/code OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1; mkdir -p "$V/claims-$S"
work() { for l in "$V"/lists/$S-*.txt; do k=$(basename "$l" .txt); mkdir "$V/claims-$S/$k" 2>/dev/null || continue
  nice -n 5 "$PORYGON_PYTHON" -m scripts.netv2_evidence.evidence /vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot/net.pt /vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot/P4.pt "$F" "$l" "$N" "$V/claims-$S/$k/out.gz" cuda $([ "$N" = seat ] && echo "$V/truth.json") > "$V/log/$k.log" 2>&1 < /dev/null && mv "$V/claims-$S/$k/out.gz" "$V/parts-$S/$k.jsonl.gz" || echo "$k failed" >> "$V/problems.txt"; done; }
for _ in $(seq "$5"); do work & sleep 2; done; wait
