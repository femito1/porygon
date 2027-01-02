#!/usr/bin/env bash
# train.sh : the training run of PREREG.md on the A40: halfrate = the finished control of TERAMATCH once more, from the same sighted network with the same seeds, but with half the learning rate (3.5e-5 for 7e-5); the cooldown ends at the same 7e-6. Then the match (eval.sh).
# Made from scripts/netv2_noaux/train.sh (same saving, restarts, guards, checks); the control is only read, through links. The trainer is TERAMATCH's pinned tree.
# Runs in an A40 job, alone on the card. If the job's time is over first, it is started again in the next one and goes on, until DONE / FAILED / STOP (the shared disk, where a job would look for it, takes no file).
# Stages: first (to +32M steps) -> second (to +64M) -> cd (5M more). Each goes on from its newest regular checkpoint. Files: STATUS, halfrate.pt, halfrate/{pool,first,second,cd}/, TIME, eval/.
set -u; ulimit -Su hard 2>/dev/null
[ -n "${HR_REHEARSAL:-}${HR_TEST:-}" ] || for v in $(compgen -e HR_); do unset "$v"; done; unset PYTHONOPTIMIZE  # the real run takes no setting from outside; the checks are assertions
B=${HR_B:-/vol/bitbucket/fr1226/porygon-ws-netv2}; D=${HR_DIR:-/homes/fr1226/porygon-runs/halfrate}; T=${HR_TREE:-/homes/fr1226/porygon-runs/halfrate/tree}; I=${HR_INLINE:-$D/INLINE_CMD} ME="bash $T/scripts/netv2_halfrate/train.sh"
. $B/pkmnbot/common.sh
PY=${HR_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}; export PYTHONPATH=$T/src:$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=$B/council/sight-20261220/sight-300.pt BASE_SHA=${HR_SHA:-a99f350ed3659e31} POOL=$B/council/sight-20261220/sight/pool S0=5685054256 SEED=${HR_SEED:-9123100}
M1=${HR_M1:-32000000} M2=${HR_M2:-64000000} CD=${HR_CD:-5000000} MICRO=${HR_MICRO:-2048} CACHE=${HR_CACHE:-512} CACHE_CPU=${HR_CACHE_CPU:-200} FEW=""; [ "${HR_FEW:-0}" != 1 ] || FEW=--few
END=${HR_END:-${SLURM_JOB_END_TIME:?}} MARGIN=1800
HERE=${HR_NEAR:-/tmp}/ws-halfrate-${SLURM_JOB_ID:?}  # what a trainer writes, first: this machine's memory
ARM="" STAGE="" keeper=""
mkdir -p "$D"; cd "$D" || exit 1; exec 9> "$D/lock"; flock -n 9 || { echo "already running"; exit 1; }
say() { echo "$(date -u +%FT%TZ) ${SLURM_JOB_ID:-} $*" | tee -a "$D/STATUS"; }
armed() { [ "$(cat "$I" 2>/dev/null)" = "$ME" ]; }
arm() { armed || { echo "$ME" > "$I.halfrate" && [ "$(cat "$I.halfrate")" = "$ME" ] && mv -f "$I.halfrate" "$I"; } 2>/dev/null; armed; }  # the next job starts this script
disarm() { ! armed || rm -f "$I"; }
die() { say "FAILED: $*"; echo "$*" > "$D/FAILED"; disarm; exit 1; }
[ ! -e "$D/FAILED" ] || { disarm; echo "FAILED: $(cat "$D/FAILED")"; exit 1; }
[ ! -e "$D/DONE" ] || { disarm; exit 0; }
[ ! -e "$D/STOP" ] || { say "STOP"; disarm; exit 0; }
left() { echo $(( END - MARGIN - $(date -u +%s) )); }
sum() { sha256sum "$1" | cut -c1-16; }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
later() { until arm; do [ $(( END - $(date -u +%s) )) -gt 240 ] || { say "$*: NOT ARMED for the next job"; exit 1; }; sleep 30; done; say "$*: goes on in the next job"; exit 0; }
budget() { "$PY" "$T/scripts/netv2_halfrate/budget.py" "$D" "$@" $FEW; }

home() {  # what the trainer of this stage has written goes to the home folder: first all but the checkpoints (logs, guards, new opponents), then the checkpoints that were there before: so the log always covers them.
  # A checkpoint leaves this memory once its copy reads the same; the two newest are kept there
  local h=$HERE/$ARM/$STAGE r=$D/$ARM/$STAGE k ks
  [ -n "$STAGE" ] && [ -d "$h/run" ] || return 0
  ks=$(ls "$h"/run/checkpoints/ckpt_*.pt 2>/dev/null); mkdir -p "$r/run/checkpoints" || return 1
  rsync -aq --exclude=/run/tb --exclude='*.tmp' --exclude=/run/checkpoints "$h/" "$r/" && rsync -aq --ignore-existing --no-links --include='[0-9]*.pt' --exclude='*' "$HERE/$ARM/pool/" "$D/$ARM/pool/" || return 1
  for k in $ks; do rsync -aq "$k" "$r/run/checkpoints/" && cmp -s "$k" "$r/run/checkpoints/$(basename "$k")" && rm -f "$k" || return 1; done
  ls "$r"/run/checkpoints/ckpt_*.pt 2>/dev/null | sort | head -n -2 | while read -r k; do rm -f "$k"; done; }
bye() { [ -z "$keeper" ] || kill "$keeper" 2>/dev/null; if home; then rm -rf "$HERE"; else say "$ARM $STAGE: the last files could not be saved, they stay in $HERE on $(hostname -s)"; fi; }
trap bye EXIT; trap 'exit 143' TERM INT
surely() { until "$@"; do echo "$(date -u +%FT%TZ) not done, again in 2 minutes: $*"; [ "$(left)" -gt 600 ] || return 1; sleep "${HR_AGAIN:-120}"; done; }
near() {  # near BEST : the opponents as this start finds them: links to SIGHT's pool, and this arm's own newer ones up to step BEST (names and times as they were). Every file is there and can be read, or it fails
  local k p=$HERE/$ARM/pool own=0; rm -rf "$p"; mkdir -p "$HERE/$ARM" "$D/$ARM/pool" || return 1
  cp -rs "$POOL" "$p" || return 1
  for k in "$D/$ARM/pool"/[0-9]*.pt; do
    [ -f "$k" ] || continue
    if [ $((10#$(basename "$k" .pt))) -le "$1" ]; then cp -p "$k" "$p/" || return 1; own=$((own + 1)); else rm -f "$k"; fi  # else: newer than the state we go on from
  done
  (cd "$p" && find -L . -type f -name '*.pt' -printf '%s %P\n' | sort -k2) > "$HERE/$ARM/pool.now" || return 1
  [ "$(comm -23 <(sort "$D/POOL") <(sort "$HERE/$ARM/pool.now") | wc -l)" = 0 ] && [ "$(wc -l < "$HERE/$ARM/pool.now")" = $(( $(wc -l < "$D/POOL") + own )) ] || { echo "opponents missing"; return 1; }
  [ "$(find -L "$p" -type f -name '*.pt' -print0 | xargs -0 -P 8 -n 100 head -qc 1 2>/dev/null | wc -c)" = "$(wc -l < "$HERE/$ARM/pool.now")" ] || { echo "opponents that can not be read"; return 1; }; }
publish() { rm -f "$2.tmp"; cp "$1" "$2.tmp" && cmp -s "$1" "$2.tmp" && chmod a-w "$2.tmp" && mv "$2.tmp" "$2"; }
count() { echo "$2" > "$1/starts.tmp" && [ "$(cat "$1/starts.tmp")" = "$2" ] && mv "$1/starts.tmp" "$1/starts"; }
guards() {  # nothing goes on from a run whose guard has tripped, also when an earlier job was cut off before it noticed
  local g; for g in "$D/$ARM/$STAGE/run" "$HERE/$ARM/$STAGE/run"; do
    [ ! -e "$g/GUARD_TRIPPED" ] || die "$ARM $STAGE: guard: $(head -c 300 "$g/GUARD_TRIPPED")"; [ ! -e "$g/POOL_ALARM" ] || die "$ARM $STAGE: opponents: $(head -c 300 "$g/POOL_ALARM")"; done; }

run() { # ARM STAGE SEED FROM TOTAL ARGS... : until TOTAL steps; leaves ARM/STAGE/final.pt. Trusted are regular checkpoints and the last state of a trainer that ended cleanly (it becomes one), if the log covers them
  local r h seed=$3 from=$4 total=$5 best f k rc got crash=0; ARM=$1 STAGE=$2; r=$D/$ARM/$STAGE h=$HERE/$ARM/$STAGE; shift 5
  mkdir -p "$r"; guards
  while [ ! -e "$r/final.pt" ]; do
    surely home || die "$ARM $STAGE: not saved"; guards; best=$(steps_of "$from"); f=$from; [ "$best" -gt 0 ] || die "$from unreadable"
    read -r got k < <(budget newest "$ARM" "$STAGE"); [ -n "${got:-}" ] || die "$ARM $STAGE: checkpoints"
    [ "$got" -le "$best" ] || { best=$got; f=$k; }
    for k in "$r"/run/checkpoints/ckpt_*.pt; do got=$(basename "$k" .pt); [ ! -f "$k" ] || [ $((10#${got#ckpt_})) -le "$best" ] || mv "$k" "$k.dropped"; done  # not covered by the log, or damaged
    [ "$best" -lt "$total" ] || { surely publish "$f" "$r/final.pt" || die "$ARM $STAGE: publish"; say "$ARM $STAGE: $best steps, $(sum "$r/final.pt")"; break; }
    [ "$(left)" -gt 1200 ] || later "$ARM $STAGE at $best"
    k=$(cat "$r/starts" 2>/dev/null || echo 0); surely count "$r" $((k + 1)) || die "$r: starts"
    surely near "$best" || die "$ARM $STAGE: opponents"
    say "$ARM $STAGE: from $(basename "$f") ($best) to $total, seed $((seed + 100 * k)), $(find -L "$HERE/$ARM/pool" -maxdepth 1 -name '*.pt' | wc -l) + $(ls "$HERE/$ARM/pool/frozen" | wc -l) opponents, on $(hostname -s), $CARD, $(nproc) cores, $(( $(left) / 60 )) min left"
    mkdir -p "$h/run/checkpoints"; [ ! -f "$r/stdout.log" ] || cp -p "$r/stdout.log" "$h/" || die "$h"; [ ! -f "$r/run/train.log" ] || cp -p "$r/run/train.log" "$h/run/" || die "$h"  # both logs go on where they ended
    (while sleep 240; do home; arm; done) >> "$HERE/home.log" 2>&1 9>&- & keeper=$!
    "$PY" -u -m "${HR_TRAINER:-porygon.v2.train}" --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
      --rollout 40960 --batch-size 4096 --micro-batch "$MICRO" --n-epochs 3 --lr 3.5e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
      --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
      --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
      --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
      --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
      --stacked-opp --snapshot-cache "$CACHE" --snapshot-cache-cpu "$CACHE_CPU" --snapshot-every 2500000 --checkpoint-every "${HR_CKPT:-5000000}" --stall-seconds 900 --eval-every 1000000000000 --grad-ratio-every 10 \
      --own-tera-visible --seed $((seed + 100 * k)) --resume "$f" --total-steps "$total" --max-hours "$(awk -v s="$(left)" 'BEGIN {printf "%.3f", s / 3600}')" --run-dir "$h/run" --pool-dir "$HERE/$ARM/pool" "$@" >> "$h/stdout.log" 2>&1 9>&-
    rc=$?; kill $keeper; wait $keeper 2>/dev/null; keeper=""; guards; surely home || die "$ARM $STAGE: not saved"
    got=$best
    if [ $rc = 0 ]; then
      got=$(steps_of "$h/run/final_model.pt"); [ "$got" -gt "$best" ] || die "$ARM $STAGE: a clean end without progress"
      k=ckpt_$(printf %011d "$got").pt; [ -e "$r/run/checkpoints/$k" ] || mv "$h/run/final_model.pt" "$h/run/checkpoints/$k" || die "$k"
      [ "$got" -lt "$total" ] || continue
    fi
    [ "$(left)" -gt 1200 ] || later "$ARM $STAGE at $got"
    crash=$((crash + 1)); say "$ARM $STAGE: trainer ended with $rc at $got"; [ $crash -lt 3 ] || die "$ARM $STAGE: 3 early ends"; sleep "${HR_AGAIN:-30}"
  done
  if [ ! -s "$r/CHECKED" ]; then budget check "$ARM" "$STAGE" > "$r/check.txt" 2>&1 || die "$ARM $STAGE: $(tail -n 1 "$r/check.txt")"; surely publish "$r/check.txt" "$r/CHECKED" || die "$r/CHECKED"; say "$(cat "$r/CHECKED")"; fi
  rm -rf "$h"; rm -f "$r/run/final_model.pt" "$r/run/ema_model.pt" "$r"/run/checkpoints/ckpt_*.pt; STAGE=""  # final.pt is the last of them; the home folder is short of room
}
at() { local s; s=$(steps_of "$1"); [ "$s" -gt "$S0" ] || die "$1 unreadable"; S=$s; }

# --- nothing starts without the checked code, opponents and start network
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[ -s "$D/CODE" ] && (cd "$T" && sha256sum -c --quiet "$D/CODE") || die "the code is not the checked one"
[ -s "$D/POOL" ] || die "no list of the opponents"
if [ -z "${HR_REHEARSAL:-}" ]; then
  [ "$(cat "$D/READY" 2>/dev/null)" = "$(sum "$D/CODE") $(sum "$D/POOL") $BASE_SHA" ] || die "the rehearsal has not passed with this code, these opponents and this start network (READY)"
  case $CARD in *A40*) ;; *) die "not an A40: $CARD";; esac
fi
arm || say "could not re-arm yet, tried again every 4 minutes"
for old in "${HERE%/*}"/ws-halfrate-*; do [ ! -O "$old" ] || [ "$old" = "$HERE" ] || say "left by an earlier job, not touched: $old ($(du -sh "$old" 2>/dev/null | cut -f1))"; done
mkdir -p "$HERE"
(cat "$POOL"/*.pt "$POOL"/frozen/*.pt > /dev/null 2>&1) 9>&- &  # 25 GB read ahead: a fresh machine has none of it in memory
[ "$(sum "$D/control/cd/final.pt")" = "${HR_CONTROL:-80375f5537c0fe1b}" ] && [ "$(sum "$D/control.pt")" = "$BASE_SHA" ] || die "the control is not the finished one"
if [ ! -e "$D/START" ]; then
  [ "$(sum "$BASE")" = "$BASE_SHA" ] || die "the start network is not the registered one"
  ln -f "$(readlink -f "$D/control.pt")" "$D/halfrate.pt" 2>/dev/null || surely publish "$BASE" "$D/halfrate.pt" || die "the start network"  # the same file as the control's, checked above, which nobody writes to
  echo "halfrate $(sum "$D/halfrate.pt") code $(sum "$D/CODE") opponents $(sum "$D/POOL") seed $SEED" > "$D/START.tmp" && [ -s "$D/START.tmp" ] && mv "$D/START.tmp" "$D/START" || die START; say "start: $(cat "$D/START")"
fi
[ "$(cat "$D/START")" = "halfrate $BASE_SHA code $(sum "$D/CODE") opponents $(sum "$D/POOL") seed $SEED" ] && [ "$(sum "$D/halfrate.pt")" = "$BASE_SHA" ] || die "code, opponents, seed or start network changed since the start"

run halfrate first  $((SEED + 1)) "$D/halfrate.pt" $((S0 + M1)) --guard-entropy-min 0.5
run halfrate second $((SEED + 2)) "$D/halfrate/first/final.pt" $((S0 + M2)) --guard-entropy-min 0.5
at "$D/halfrate/second/final.pt"
run halfrate cd     $((SEED + 3)) "$D/halfrate/second/final.pt" $((S + CD)) --cooldown-start "$S" --final-lr-frac 0.2 --guard-entropy-min 0.35
if [ ! -s "$D/TIME" ]; then budget end > "$D/time.txt" 2>&1 || die "time: $(tail -n 1 "$D/time.txt")"; surely publish "$D/time.txt" "$D/TIME" || die "TIME"; say "trained. $(cat "$D/TIME")"; fi
bash "$T/scripts/netv2_halfrate/eval.sh" 9>&- || { [ "$(left)" -gt 0 ] || later "the match"; die "the match, see eval/STATUS"; }
grep -qE '^(ADVANCE|CLOSED|UNDECIDED|NO VERDICT|MATCHED DECISIONS ONLY)' "$D/eval/RESULT.txt" || die "the match left no verdict"
touch "$D/DONE"; disarm; say DONE
