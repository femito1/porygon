#!/usr/bin/env bash
# run_sight.sh : the SIGHT arm (PREREG.md) on the A40. Runs from runs/g9/INLINE_CMD while G9P4 waits, and goes on in the next job by itself.
# Stages: sight to S0+64M (published) -> to S0+300M (published) -> cooldown sight -> cooldown blind (the main run's own checkpoint) -> DONE.
# Every start continues from the newest saved state. It re-arms INLINE_CMD for the next job at its start and removes it at DONE / FAILED / STOP.
set -u
ulimit -Su hard 2>/dev/null
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=${SIGHT_DIR:-$B/council/sight-20261220}; R=$B/council/rare-20261218; T=$B/tree-2e03cc6
. $B/pkmnbot/common.sh  # PORYGON_PS = the November sets, PORYGON_NODE
PY=$B/../gloria/.venv/bin/python; INLINE=${SIGHT_INLINE:-$B/runs/g9/INLINE_CMD}
export PYTHONPATH=$T/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
S=$R/S-ckpt.pt; S0=5385020676; S_SHA=90743d7fd5803e2a; SEED=9121801
M1=${SIGHT_M1:-64000000}; M2=${SIGHT_M2:-300000000}; CD=${SIGHT_CD:-5000000}
END=${SIGHT_END:-${SLURM_JOB_END_TIME:-0}}; MARGIN=1800
mkdir -p "$D"
say() { echo "$(date -u +%FT%TZ) ${SLURM_JOB_ID:-} $*" | tee -a "$D/STATUS"; }
fail() { say "FAILED: $*"; echo "$*" >> "$D/FAILED"; rm -f "$INLINE"; exit 1; }
later() { say "pausing: $* (continues in the next job)"; exit 0; }
[ ! -e "$D/FAILED" ] || { rm -f "$INLINE"; exit 1; }
[ ! -e "$D/DONE" ] || { rm -f "$INLINE"; exit 0; }
[ ! -e "$D/STOP" ] || { say "STOP file: not continuing"; rm -f "$INLINE"; exit 0; }
[ "$END" -gt 0 ] || fail "no job end time"
echo "bash $D/run_sight.sh" > "$INLINE.sight" && mv -f "$INLINE.sight" "$INLINE"
left() { echo $(( END - MARGIN - $(date -u +%s) )); }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
newest() {  # newest RUN_DIR : the saved state with the most steps that loads
  local best="" bs=0 f s
  for f in "$1/final_model.pt" $(ls "$1"/checkpoints/ckpt_*.pt 2>/dev/null | sort | tail -n 2); do
    [ -f "$f" ] || continue; s=$(steps_of "$f"); if [ "$s" -gt "$bs" ]; then best=$f; bs=$s; fi
  done; echo "$best"
}
COMMON=(--format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448
  --rollout 40960 --batch-size 4096 --micro-batch 2048 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754
  --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap
  --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000
  --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt
  --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5
  --stacked-opp --snapshot-cache 512 --snapshot-cache-cpu 200 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900
  --eval-every 1000000000000 --grad-ratio-every 10)

train() {  # train NAME START TOTAL [args]: run NAME from its newest state (or START) until TOTAL steps; at most 3 crashes
  local name=$1 start=$2 total=$3 r=$D/$1 from got rc crash=0 first; shift 3
  while :; do
    from=$(newest "$r/run"); first=()
    if [ -z "$from" ]; then from=$start; first=(--seed "$SEED"); else
      got=$(steps_of "$from"); [ "$got" -lt "$total" ] || return 0
      for f in "$r"/pool/[0-9]*.pt; do n=$(basename "$f" .pt); [ $((10#$n)) -le "$got" ] || rm -f "$f"; done  # snapshots newer than the state we go on from
    fi
    [ "$(left)" -gt 1200 ] || later "$name before $total"
    say "$name: from $(basename "$from") ($(steps_of "$from")) to $total, $(( $(left) / 60 )) min left"
    "$PY" -u -m porygon.v2.train "${COMMON[@]}" "$@" "${first[@]}" --resume "$from" --total-steps "$total" \
      --max-hours "$(awk -v s="$(left)" 'BEGIN {printf "%.3f", s / 3600}')" --run-dir "$r/run" --pool-dir "$r/pool" >> "$r/stdout.log" 2>&1
    rc=$?; got=$(steps_of "$(newest "$r/run")")
    say "$name: trainer ended with $rc at $got"
    [ ! -e "$r/run/GUARD_TRIPPED" ] || fail "$name: guard tripped: $(head -c 300 "$r/run/GUARD_TRIPPED")"
    [ "$got" -lt "$total" ] || return 0
    [ "$(left)" -gt 1200 ] || later "$name at $got"
    crash=$((crash + 1)); [ "$crash" -lt 3 ] || fail "$name: the trainer stopped early 3 times (last exit $rc)"
    sleep 20
  done
}
publish() {  # publish RUN_NAME OUT : its final state, read-only, whole
  [ -e "$D/$2" ] && return 0
  cp "$D/$1/run/final_model.pt" "$D/$2.tmp" && chmod a-w "$D/$2.tmp" && mv "$D/$2.tmp" "$D/$2" || fail "publish $2"
  say "published $2: $(steps_of "$D/$2") steps, sha $(sha256sum "$D/$2" | cut -c1-16)"
}

[ "$(sha256sum "$S" | cut -c1-16)" = "$S_SHA" ] || fail "S checksum"
if [ ! -d "$D/sight/pool" ]; then
  [ "$(cd "$R/pool-pinned" && find . -type f | sort | xargs ls -l | awk '{print $5, $9}')" = "$(cat "$R/POOL_MANIFEST.txt")" ] || fail "pinned pool differs from its manifest"
  mkdir -p "$D/sight" && rm -rf "$D/sight/pool.tmp" && cp -al "$R/pool-pinned" "$D/sight/pool.tmp" && mv "$D/sight/pool.tmp" "$D/sight/pool" || fail "pool copy"
fi
if [ ! -e "$D/sight-064.pt" ]; then
  train sight "$S" $((S0 + M1)) --own-tera-visible --guard-entropy-min 0.5 --kl-monitor "$S" --kl-monitor-until $((S0 + 2000000)); publish sight sight-064.pt
fi
if [ ! -e "$D/sight-300.pt" ]; then
  train sight "$S" $((S0 + M2)) --own-tera-visible --guard-entropy-min 0.5; publish sight sight-300.pt
fi
cool() {  # cool NAME BRANCH POOL [args] : 5M steps, cosine to x0.1, entropy floor 0.35
  local name=$1 branch=$2 pool=$3 s f n; shift 3
  [ -e "$D/$name.pt" ] && return 0
  s=$(steps_of "$branch"); [ "$s" -gt 0 ] || fail "$name: unreadable branch $branch"
  if [ ! -d "$D/$name/pool" ]; then
    mkdir -p "$D/$name" && rm -rf "$D/$name/pool.tmp" && cp -al "$pool" "$D/$name/pool.tmp" || fail "$name: pool copy"
    for f in "$D/$name"/pool.tmp/[0-9]*.pt; do n=$(basename "$f" .pt); [ $((10#$n)) -le "$s" ] || rm -f "$f"; done
    mv "$D/$name/pool.tmp" "$D/$name/pool" || fail "$name: pool"
  fi
  train "$name" "$branch" $((s + CD)) --cooldown-start "$s" --final-lr-frac 0.1 --guard-entropy-min 0.35 "$@"; publish "$name" "$name.pt"
}
cool sight-cd "$D/sight-300.pt" "$D/sight/pool" --own-tera-visible
if [ ! -e "$D/blind-300.pt" ]; then  # the main run's first checkpoint at or above S0 + M2
  f=$(ls "$B"/runs/r1/*/G9q/checkpoints/ckpt_*.pt | awk -F'ckpt_|[.]pt' -v m=$((S0 + M2)) '$(NF-1) + 0 >= m {print $(NF-1), $0}' | sort -n | head -n 1 | cut -d' ' -f2-)
  [ -n "$f" ] || fail "no main-run checkpoint at or above $((S0 + M2))"
  cp "$f" "$D/blind-300.tmp" && chmod a-w "$D/blind-300.tmp" && mv "$D/blind-300.tmp" "$D/blind-300.pt" || fail "blind copy"
  dirname "$(dirname "$f")" > "$D/blind-300.from"; say "blind-300.pt = $f"
fi
cool blind-cd "$D/blind-300.pt" "$(cat "$D/blind-300.from")/pool"
touch "$D/DONE"; rm -f "$INLINE"; say "DONE"
