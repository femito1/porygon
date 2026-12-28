#!/usr/bin/env bash
# train.sh small | big : one arm of PREREG.md on one T4, from the same sighted network. small = as it is (5.8M parameters), big = twice as wide (widen.py, 19.5M). Started again, it goes on
# from its newest regular checkpoint. Stages: warm (1.5M steps at a seventh of the rate: the optimizer starts empty) -> rate (1M steps; big tries three rates) -> main to look 1 -> main to the end -> cooldown.
# Files in council/size-20261224: STATUS, base.pt, wide.pt, pool/, {small,big}/{warm,rate-*,main,cd}/, RATE, STEPS, GO, GO2, STOP.
set -u; ulimit -Su hard
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/size-20261224; ARM=$1; A=$D/$ARM; T=$B/tree-2e03cc6; mkdir -p "$A"
. $B/pkmnbot/common.sh
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; export PYTHONPATH=$T/src:$D/code OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEED=9122401 S0=5685054256 WARM=1500000 RATE=1000000 HALF=150000000 FULL=300000000 COOL=5000000
END=${SLURM_JOB_END_TIME:?}; MARGIN=1200
NEAR=${SIZE_NEAR:-/tmp}/ws-size-${SLURM_JOB_ID:?}-$ARM  # the pool in this machine's memory (PREREG.md, "Change of 2026-12-25")
HERE=${NEAR%/*}/ws-size-run-$SLURM_JOB_ID-$ARM  # what a trainer writes (logs, charts, checkpoints): here first, copied to the shared disk by home(), which may be full for hours (PREREG.md, "Change of 2026-12-27")
exec 9> "$A/lock-2"; flock -n 9 || { echo "$ARM already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) ${SLURM_JOB_ID:-} $ARM: $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; echo "$*" > "$A/FAILED"; exit 1; }
[ ! -e "$A/FAILED" ] || die "$(cat "$A/FAILED")"
sum() { sha256sum "$1" | cut -c1-16; }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
left() { echo $(( END - MARGIN - $(date -u +%s) )); }
await() { until [ -e "$D/$1" ]; do [ ! -e "$D/STOP" ] || { say "STOP"; exit 0; }; [ "$(left)" -gt 0 ] || { say "no $1 before the job ends"; exit 0; }; sleep 60; done; }

# Left by an earlier job of this arm (the lock is ours): copies of opponents go. What a trainer wrote (ws-size-run-*, which the same pattern used to match) and this job's own files stay until the shared disk has them: the
# start of a stage saves them (home) before it looks for the newest checkpoint. (Codex's review of 2026-12-28: a second start in the same job deleted checkpoints that the full disk had refused.)
for old in "${NEAR%/*}"/ws-size-[0-9]*-"$ARM"; do [ ! -O "$old" ] || [ "$old" = "$NEAR" ] || rm -rf "$old"; done
bye() {  # NEAR holds the only copy of snapshots that the shared disk has refused: it goes when they are all there
  local h s kept=0
  for h in "$HERE"/*/; do [ -d "$h" ] || continue; s=$(basename "$h"); if [ ! -d "$A/$s/pool" ] || [ -e "$A/$s/final.pt" ] || far "$A/$s/pool"; then :; else kept=1; fi; if home "$A/$s"; then rm -rf "$h"; else kept=1; fi; done
  if [ $kept = 0 ]; then rm -rf "$NEAR"; else echo "$(date -u +%FT%TZ) $ARM: the shared disk does not take the last files, they stay in $HERE and $NEAR on $(hostname -s)"; fi; }
trap bye EXIT; trap 'exit 143' TERM INT
near() {  # near STAGE_POOL : $NEAR becomes a copy of it, with the same names and times (the trainer's four newest go by time)
  mkdir -p "$NEAR"; rsync -a --delete "$1/" "$NEAR/" && [ "$(find "$1" -name '*.pt' | wc -l)" = "$(find "$NEAR" -name '*.pt' | wc -l)" ]; }
far() {  # far STAGE_POOL : the snapshots that the trainer has added go to the shared disk, where the next stage, or a start on another machine, finds them
  rsync -a --ignore-existing --include='[0-9]*.pt' --exclude='*' "$NEAR/" "$1/"; }
home() {  # home STAGE : what the trainer of this stage has written here goes to the shared disk; a file there is replaced only by a whole one. A checkpoint leaves this memory once its copy reads the same
  local h=$HERE/$(basename "$1") k
  [ -d "$h/run" ] || return 0
  rsync -a --exclude=/run/tb --exclude='*.tmp' "$h/" "$1/" || return 1
  for k in "$h"/run/checkpoints/ckpt_*.pt; do [ ! -f "$k" ] || ! cmp -s "$k" "$1/run/checkpoints/$(basename "$k")" || rm -f "$k"; done; }
surely() {  # again until it works: a full disk is not a reason to stop
  until "$@"; do echo "$(date -u +%FT%TZ) $ARM: the shared disk does not take it, again in 2 minutes: $*"; [ "$(left)" -gt 600 ] || return 1; sleep 120; done; }
link_pool() { mkdir -p "$2" && rm -rf "$2/pool.tmp" && cp -al "$1" "$2/pool.tmp" && mv "$2/pool.tmp" "$2/pool"; }
publish() { rm -f "$2/final.tmp"; cp "$1" "$2/final.tmp" && cmp -s "$1" "$2/final.tmp" && chmod a-w "$2/final.tmp" && mv "$2/final.tmp" "$2/final.pt"; }
count() { echo "$2" > "$1/starts.tmp" && [ "$(cat "$1/starts.tmp")" = "$2" ] && mv "$1/starts.tmp" "$1/starts"; }

run() { # NAME SEED FROM POOL_FROM TOTAL ARGS... : the stage NAME from the network FROM to TOTAL steps; leaves NAME/final.pt. Every start of a stage draws new teams (SEED + 0, 1, ...), the same ones in
  # both arms. Trusted are regular checkpoints and the last state of a trainer that ended cleanly (it becomes one); after a crash final_model.pt may hold half an update and is ignored.
  local r=$A/$1 h=$HERE/$1 seed=$2 seed_now from=$3 pool=$4 total=$5 best f k rc got keeper crash=0; shift 5
  [ ! -e "$r/final.pt" ] || return 0
  [ -d "$r/pool" ] || surely link_pool "$pool" "$r" || die "$r: pool"
  while :; do
    surely home "$r" || die "$(basename "$r"): not saved"
    [ ! -d "$h/run" ] || [ ! -d "$NEAR" ] || surely far "$r/pool" || die "$(basename "$r"): snapshots not saved"  # a second start in this job: near() below would delete those that only this machine has
    f=$from; best=$(steps_of "$from"); [ "$best" -gt 0 ] || die "$r: $from unreadable"
    for k in "$r"/run/checkpoints/ckpt_*.pt; do [ -f "$k" ] || continue; got=$(steps_of "$k"); [ "$got" -le "$best" ] || { best=$got; f=$k; }; done
    [ "$best" -lt "$total" ] || { surely publish "$f" "$r" || die "$r: publish"; say "$(basename "$r"): $best steps, $(sum "$r/final.pt")"; return 0; }
    for k in "$r"/pool/[0-9]*.pt; do got=$(basename "$k" .pt); [ $((10#$got)) -le "$best" ] || rm -f "$k"; done  # snapshots newer than the state we go on from
    [ "$(left)" -gt 1800 ] || { say "$(basename "$r") waits at $best for the next job"; exit 0; }
    k=$(cat "$r/starts" 2>/dev/null || echo 0); surely count "$r" $((k + 1)) || die "$r: starts"; seed_now=$((seed + k))
    near "$r/pool" || die "$(basename "$r"): the pool does not fit into /tmp"
    say "$(basename "$r"): from $(basename "$f") ($best) to $total, seed $seed_now, on $(hostname -s), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${SLURM_CPUS_ON_NODE:-?} cores"
    mkdir -p "$h/run/checkpoints"; [ ! -f "$r/stdout.log" ] || cp -p "$r/stdout.log" "$h/" || die "$h"; [ ! -f "$r/run/train.log" ] || cp -p "$r/run/train.log" "$h/run/" || die "$h"  # both logs go on where they ended
    (while sleep 240; do far "$r/pool"; home "$r"; done) 9>&- & keeper=$!
    "$PY" -u -m porygon.v2.train --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
      --rollout 40960 --batch-size 4096 --micro-batch 1024 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
      --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
      --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
      --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
      --guard-entropy-min 0.5 --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
      --stacked-opp --snapshot-cache 96 --snapshot-cache-cpu 0 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900 --eval-every 1000000000000 --grad-ratio-every 0 \
      --own-tera-visible --seed $seed_now --resume "$f" --total-steps "$total" --max-hours "$(awk -v s="$(left)" 'BEGIN {printf "%.3f", s / 3600}')" --run-dir "$h/run" --pool-dir "$NEAR" "$@" >> "$h/stdout.log" 2>&1 9>&-
    rc=$?; kill $keeper; wait $keeper 2>/dev/null; surely far "$r/pool" || die "$(basename "$r"): snapshots not saved"; [ ! -e "$h/run/GUARD_TRIPPED" ] || { surely home "$r"; die "$(basename "$r"): guard: $(head -c 300 "$h/run/GUARD_TRIPPED")"; }
    got=$best
    if [ $rc = 0 ]; then
      got=$(steps_of "$h/run/final_model.pt"); [ "$got" -gt "$best" ] || die "$(basename "$r"): a clean end without progress"
      k=$h/run/checkpoints/ckpt_$(printf %011d "$got").pt; [ -e "$k" ] || mv "$h/run/final_model.pt" "$k" || die "$(basename "$r"): $k"
      [ "$got" -lt "$total" ] || continue
    fi
    [ "$(left)" -gt 1800 ] || { say "$(basename "$r") pauses at $got"; exit 0; }
    crash=$((crash + 1)); say "$(basename "$r"): trainer ended with $rc at $got"; [ $crash -lt 3 ] || die "$(basename "$r"): 3 early ends"; sleep 30
  done
}

await READY  # job.sbatch big has made the common start
await GO
[ "$(sum "$D/base.pt")" = "$(cat "$D/BASE_SHA")" ] || die "base"
[ $ARM = small ] && START=$D/base.pt || START=$D/wide.pt
[ -e "$START" ] || die "no $START"
run warm $SEED "$START" "$D/pool" $((S0 + WARM)) --reset-optimizer --lr 1e-05
S1=$(steps_of "$A/warm/final.pt"); [ "$S1" -ge $((S0 + WARM)) ] || die "warm/final.pt reads $S1"
if [ $ARM = small ]; then RATES="7e-05"; else RATES="7e-05 5e-05 3.5e-05"; fi
for x in $RATES; do run "rate-$x" $((SEED + 100)) "$A/warm/final.pt" "$A/warm/pool" $((S1 + RATE)) --lr "$x"; done
LR=7e-05 F=1
if [ $ARM = big ]; then
  await small/rate-7e-05/final.pt
  if [ ! -e "$D/STEPS" ]; then "$PY" "$D/code/scripts/netv2_size/rate.py" "$D" rate > "$D/rate.txt" || die "rate.py"; say "$(cat "$D/rate.txt")"; fi
  LR=$(cat "$D/RATE") F=$(cat "$D/STEPS")
fi
part() {  # small: the steps themselves; big: its share
  awk -v n="$1" -v f="$F" 'BEGIN {printf "%d", n * f}'; }
run half $((SEED + 200)) "$A/rate-$LR/final.pt" "$A/rate-$LR/pool" $((S0 + $(part $HALF))) --lr "$LR"
await GO2   # look 1 (raw, PREREG.md) allows the second half
T_FULL=$((S0 + FULL)) C=$COOL
if [ $ARM = big ]; then
  if [ ! -e "$D/FULL" ]; then "$PY" "$D/code/scripts/netv2_size/rate.py" "$D" half > "$D/half.txt" || die "rate.py half"; say "$(cat "$D/half.txt")"; fi
  T_FULL=$(cat "$D/FULL") C=$(cat "$D/COOL")
fi
run full $((SEED + 300)) "$A/half/final.pt" "$A/half/pool" "$T_FULL" --lr "$LR"
S2=$(steps_of "$A/full/final.pt"); [ "$S2" -ge "$T_FULL" ] || die "full/final.pt reads $S2"
run cd $((SEED + 400)) "$A/full/final.pt" "$A/full/pool" $((S2 + C)) --lr "$LR" --cooldown-start "$S2" --final-lr-frac 0.1 --guard-entropy-min 0.35
[ "$(steps_of "$A/cd/final.pt")" -ge $((S2 + C)) ] || die "cd/final.pt"
say DONE; touch "$A/DONE"
