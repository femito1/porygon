#!/usr/bin/env bash
# home_end.sh small | big : a step beside train.sh (cluster: train4.sh) in the arm's own job. The shared disk is full nearly always, and after the stage "full" train.sh needs thousands of new names there (the cooldown's pool of links),
# the final networks and the markers. This waits until "full" has reached its registered number of steps, ends train.sh there and does the rest with the same program and settings, everything on the home disk:
# size-end/ARM/{full,cd}/{final.pt,stdout.log}, size-end/ARM/DONE. The pool is the one in this machine's memory, which holds what the cooldown's pool would hold. When both arms are done it gives the card back (the final starts then).
# final.sh reads size-end/view, where the stages up to the half are links to the shared disk. May be started again. (Codex astra, 2026-12-29: a home-disk route before it becomes necessary.)
set -uo pipefail; ulimit -Su hard 2>/dev/null; ARM=$1 J=${SLURM_JOB_ID:?}
B=${SE_B:-/vol/bitbucket/fr1226/porygon-ws-netv2}; D=${SE_D:-$B/council/size-20261224}; E=${SE_E:-/homes/fr1226/porygon-runs/size-end}; TMP=${SE_TMP:-/tmp}; W=${SE_WAIT:-10}
A=$D/$ARM H=$E/$ARM NEAR=$TMP/ws-size-$J-$ARM HERE=$TMP/ws-size-run-$J-$ARM RUN=$TMP/ws-size-end-$J-$ARM SEED=9122401 S0=5685054256 FULL=300000000 COOL=5000000
PY=${SE_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}; T=$B/tree-2e03cc6; END=${SLURM_JOB_END_TIME:?}
mkdir -p "$H"/{full,cd} "$E/view" || exit 1; exec 9> "$H/lock"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $J $ARM ($(hostname -s)): $*" | tee -a "$E/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
left() { echo $(( END - 1200 - $(date -u +%s) )); }
copy() { rm -f "$2.tmp"; cp "$1" "$2.tmp" && cmp -s "$1" "$2.tmp" && mv "$2.tmp" "$2" || { rm -f "$2.tmp"; return 1; }; }
trainers() { pgrep -u "$USER" -f "porygon.v2.train .*--run-dir $1" > /dev/null; }
for x in small big; do mkdir -p "$E/view/$x"; for s in warm half rate-7e-05 rate-5e-05 rate-3.5e-05; do [ ! -e "$D/$x/$s" ] || ln -sfn "$D/$x/$s" "$E/view/$x/$s"; done; for s in full cd; do ln -sfn "$E/$x/$s" "$E/view/$x/$s"; done; done
for f in RATE STEPS FULL COOL; do [ -s "$E/view/$f" ] || copy "$D/$f" "$E/view/$f" || die "$f"; done
if [ "$ARM" = small ]; then T_FULL=$((S0 + FULL)) C=$COOL LR=7e-05; else T_FULL=$(cat "$E/view/FULL") C=$(cat "$E/view/COOL") LR=$(cat "$E/view/RATE"); fi
[ "$T_FULL" -gt "$S0" ] && [ "$C" -gt 0 ] || die "steps"
if [ ! -e "$H/full/final.pt" ]; then say "waits for full at $T_FULL steps, then a cooldown of $C at $LR"
  while :; do found=
    for f in "$HERE/full/run/final_model.pt" $(ls "$HERE"/full/run/checkpoints/ckpt_*.pt "$A"/full/run/checkpoints/ckpt_*.pt 2>/dev/null | awk -F'ckpt_|[.]pt' -v t="$T_FULL" '$(NF-1) + 0 >= t') "$A/full/final.pt"; do
      [ -f "$f" ] && [ "$(steps_of "$f")" -ge "$T_FULL" ] && found=$f && break; done
    if [ -n "$found" ] && ! trainers "$HERE/full/run"; then break; fi
    [ ! -e "$HERE/full/run/GUARD_TRIPPED" ] && [ ! -e "$A/FAILED" ] && [ ! -e "$D/STOP" ] || die "train.sh has stopped: $(cat "$HERE/full/run/GUARD_TRIPPED" "$A/FAILED" 2>/dev/null | head -c 300)"
    sleep "$W"; done
  pkill -KILL -u "$USER" -f "bash .*netv2_size/train4?.sh $ARM\$"  # not TERM: its exit would remove the pool from this memory
  sleep 2; n=$found; [ -f "$n" ] || n=$(for f in "$HERE/full/run/final_model.pt" "$HERE"/full/run/checkpoints/ckpt_*.pt "$A"/full/run/checkpoints/ckpt_*.pt "$A/full/final.pt"; do [ -f "$f" ] && [ "$(steps_of "$f")" -ge "$T_FULL" ] && echo "$f" && break; done)  # it may just have been renamed
  [ -n "$n" ] || die "the state at the end of full is gone"
  cp "$HERE/full/stdout.log" "$H/full/stdout.log" 2>/dev/null || cp "$A/full/stdout.log" "$H/full/stdout.log" || die "full's log"
  until copy "$n" "$H/full/final.pt"; do say "the home disk does not take full/final.pt"; sleep 60; done; say "full: $(steps_of "$H/full/final.pt") steps, $(sha256sum "$H/full/final.pt" | cut -c1-16), kept at home; train.sh ended"
fi
S2=$(steps_of "$H/full/final.pt"); [ "$S2" -ge "$T_FULL" ] || die "full/final.pt reads $S2"
if [ ! -e "$H/cd/final.pt" ]; then
  [ -d "$NEAR/frozen" ] && [ "$(ls "$NEAR" | grep -c '^[0-9]*\.pt$')" -ge "$(ls "$A/half/pool" | grep -c '^[0-9]*\.pt$')" ] || die "the pool in memory is not whole"
  for k in "$NEAR"/[0-9]*.pt; do n=$(basename "$k" .pt); [ $((10#$n)) -le "$S2" ] || rm -f "$k"; done
  [ -n "${SE_PY:-}" ] || . $B/pkmnbot/common.sh; export PYTHONPATH=$T/src:$D/code OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  crash=0; while [ ! -e "$H/cd/final.pt" ]; do
    from=$H/full/final.pt; for k in "$H"/cd/ckpt_*.pt "$RUN"/run/checkpoints/ckpt_*.pt; do [ -f "$k" ] && [ "$(steps_of "$k")" -gt "$(steps_of "$from")" ] && from=$k; done
    [ "$(left)" -gt 1800 ] || die "the job ends before the cooldown"
    mkdir -p "$RUN/run/checkpoints"; k=$(cat "$H/cd/starts" 2>/dev/null || echo 0); echo $((k + 1)) > "$H/cd/starts"; say "cd: from $(basename "$from") ($(steps_of "$from")) to $((S2 + C)), seed $((SEED + 400 + k))"
    (while sleep 240; do cp "$RUN/stdout.log" "$H/cd/stdout.log"; done) > /dev/null 2>&1 9>&- & keeper=$!
    "$PY" -u -m porygon.v2.train --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
      --rollout 40960 --batch-size 4096 --micro-batch 1024 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
      --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
      --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
      --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
      --guard-entropy-min 0.5 --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
      --stacked-opp --snapshot-cache 96 --snapshot-cache-cpu 0 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900 --eval-every 1000000000000 --grad-ratio-every 0 \
      --own-tera-visible --seed $((SEED + 400 + k)) --resume "$from" --total-steps $((S2 + C)) --max-hours "$(awk -v s="$(left)" 'BEGIN {printf "%.3f", s / 3600}')" --run-dir "$RUN/run" --pool-dir "$NEAR" \
      --lr "$LR" --cooldown-start "$S2" --final-lr-frac 0.1 --guard-entropy-min 0.35 >> "$RUN/stdout.log" 2>&1 9>&-
    rc=$?; kill $keeper; wait $keeper 2>/dev/null; cp "$RUN/stdout.log" "$H/cd/stdout.log"; [ ! -e "$RUN/run/GUARD_TRIPPED" ] || die "cd: guard: $(head -c 300 "$RUN/run/GUARD_TRIPPED")"
    got=$(steps_of "$RUN/run/final_model.pt"); if [ $rc = 0 ] && [ "$got" -ge $((S2 + C)) ]; then
      until copy "$RUN/run/final_model.pt" "$H/cd/final.pt"; do say "the home disk does not take cd/final.pt"; sleep 60; done; say "cd: $got steps, $(sha256sum "$H/cd/final.pt" | cut -c1-16)"; break; fi
    crash=$((crash + 1)); say "cd: trainer ended with $rc at $got"; [ $crash -lt 3 ] || die "cd: 3 early ends"; sleep "$W"
  done
fi
[ "$(steps_of "$H/cd/final.pt")" -ge $((S2 + C)) ] || die "cd/final.pt"
until ln -sfn "$H/DONE" "$E/view/$ARM/DONE" && touch "$H/DONE"; do sleep 60; done; say DONE
until [ -e "$E/small/DONE" ] && [ -e "$E/big/DONE" ]; do sleep "$W"; done
say "both arms done, the job ends and the final starts"; [ -n "${SE_PY:-}" ] || { sleep 60; scancel "$J"; }
