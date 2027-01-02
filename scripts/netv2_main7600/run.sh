#!/usr/bin/env bash
# run.sh keep | cool | match : PREREG.md. keep (login node): copies the main training's first saved state at or above 7,600M decisions before its home folder drops it. cool (a T4): 5M decisions as MAIN7085's network got
# (netv2_main7085/challenger.sh); the main training is only read. match (any card that trains nothing): against SIGHT and against MAIN7085's network, raw, scored once. Each may be started again: it goes on from what is there.
set -uo pipefail; ulimit -Su hard; unset PYTHONOPTIMIZE
S=${M76_ROOT:-/homes/fr1226/porygon-runs} D=${M76_ROOT:-/homes/fr1226/porygon-runs}/main7600 B=${M76_B:-/vol/bitbucket/fr1226/porygon-ws-netv2} G=/vol/bitbucket/fr1226/gloria; PY=${M76_PY:-$G/.venv/bin/python}; ME=$1 AT=7600000000 CD=5000000
mkdir -p "$D"; exec 9> "$D/lock-$ME"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $ME ($(hostname -s)): $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
sum() { sha256sum < "$1" | cut -c1-16; }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
copy() { cp -p "$1" "$2.tmp" && cmp -s "$1" "$2.tmp" && mv "$2.tmp" "$2" || { rm -f "$2.tmp"; return 1; }; }

keep() {
  local f n
  while [ ! -e "$D/base.pt" ]; do
    for f in "$S"/sighted/ckpt/ckpt_*.pt; do n=$(basename "$f" .pt); n=${n#ckpt_}
      case $n in *[!0-9]*|"") continue;; esac; n=$((10#$n))  # no file: the pattern itself
      [ -f "$f" ] && [ "$n" -ge "$AT" ] && [ "$(steps_of "$f")" = "$n" ] && copy "$f" "$D/base.pt" && say "kept $(basename "$f"): $n decisions, $(sum "$D/base.pt")" && break; done
    [ -e "$D/base.pt" ] || sleep "${M76_AGAIN:-120}"; done; }

opponents() {  # links to the opponents of the main training at this state, whatever disk has them: every file can be read. Since 7,435M only every second to fourth one is kept at home (room), so gaps up to 10.5M are allowed there
  local d f n; rm -rf "$near/pool"; mkdir -p "$near/pool/frozen" || return 1
  d=$(ls -d "$B"/runs/r1/*-1604209/G9q/pool | tail -n 1); for f in "$d"/frozen/*.pt; do ln -s "$f" "$near/pool/frozen/"; done
  for f in "$d"/[0-9]*.pt "$S"/sighted/pool/[0-9]*.pt "$B"/runs/r1/*-16042[1-9]*/G9q/pool/[0-9]*.pt; do  # the last: what only a later folder of the run has (7,310.0M)
    [ -f "$f" ] || continue; n=$(basename "$f" .pt); [ $((10#$n)) -gt "$from" ] || [ -e "$near/pool/$n.pt" ] || [ "$(stat -Lc %s "$f")" -lt 12000000 ] || ln -sf "$f" "$near/pool/$n.pt"; done
  head -qc 1 "$near"/pool/*.pt "$near"/pool/frozen/*.pt | wc -c > "$near/read"
  ls "$near/pool" | grep pt | awk -F. -v from="$from" '{n = $1 + 0; if (n > 6788000000 && n - last > (n > 7435100000 ? 10500000 : 3200000)) bad = 1; last = n; k++} END {exit bad || k < 2600 || from - last > 10500000}' &&
    [ "$(cat "$near/read")" = "$(find "$near/pool" -name '*.pt' | wc -l)" ]; }

cool() {
  until [ -e "$D/base.pt" ]; do sleep 60; done; [ ! -e "$D/net.pt" ] || return 0
  local total try best f rc got keeper; from=$(steps_of "$D/base.pt"); [ "$from" -ge "$AT" ] || die "base.pt cannot be read"
  near=/tmp/main7600-${SLURM_JOB_ID:?}; trap 'rm -rf "$near"' EXIT
  . $B/pkmnbot/common.sh; export PYTHONPATH=$S/sighted/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for try in 1 2 3; do ! opponents || break; [ $try -lt 3 ] || die "opponents missing or with a gap"; say "opponents missing or with a gap, again in 5 minutes"; sleep 300; done
  say "cools base.pt ($from) for $CD decisions against $(ls "$near/pool" | grep -c pt) + $(ls "$near/pool/frozen" | wc -l) opponents, $(sum "$D/base.pt")"
  total=$((from + CD)); mkdir -p "$near/run/checkpoints" "$D/run"
  for try in 1 2 3 4; do [ ! -e "$D/net.pt" ] || break
    best=$D/base.pt; f=$(ls "$D"/run/ckpt_*.pt 2>/dev/null | tail -n 1); [ -z "$f" ] || [ "$(steps_of "$f")" -le "$from" ] || best=$f
    (while sleep 120; do f=$(ls "$near"/run/checkpoints/ckpt_*.pt 2>/dev/null | tail -n 1); [ -z "$f" ] || [ -e "$D/run/$(basename "$f")" ] || copy "$f" "$D/run/$(basename "$f")"; cp "$near/run/train.log" "$D/run/" 2>/dev/null; ls "$D"/run/ckpt_*.pt 2>/dev/null | head -n -1 | xargs -r rm -f; done) > /dev/null 2>&1 9>&- & keeper=$!
    "$PY" -u -m porygon.v2.train --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
      --rollout 40960 --batch-size 4096 --micro-batch 1024 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
      --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
      --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
      --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
      --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
      --stacked-opp --snapshot-cache 96 --snapshot-cache-cpu 0 --snapshot-every 2500000 --checkpoint-every 1250000 --stall-seconds 900 --eval-every 1000000000000 --grad-ratio-every 0 \
      --own-tera-visible --resume "$best" --total-steps "$total" --cooldown-start "$from" --final-lr-frac 0.1 --guard-entropy-min 0.35 --run-dir "$near/run" --pool-dir "$near/pool" >> "$D/run/stdout.log" 2>&1 9>&-
    rc=$?; kill $keeper; wait $keeper 2>/dev/null; cp "$near/run/train.log" "$D/run/"; [ ! -e "$near/run/GUARD_TRIPPED" ] || die "guard: $(head -c 300 "$near/run/GUARD_TRIPPED")"
    got=$(steps_of "$near/run/final_model.pt"); say "trainer ended with $rc at $got"
    [ "$got" -ge "$total" ] && copy "$near/run/final_model.pt" "$D/net.pt" && rm -f "$D"/run/ckpt_*.pt && say "cooled: $got decisions, $(sum "$D/net.pt")"
  done; [ -e "$D/net.pt" ] || die "not cooled in 4 tries"; }

match() {
  local T=${M76_TREE:-$S/trend/tree} H=${M76_MATCH:-$B/council/p1-tera/h2h} C=${M76_CODE:-$D/code} PAR=${M76_PAR:-3} NSH=${M76_NSH:-50} SP=${M76_SP:-400} n try k o
  [ ! -s "$D/RESULT.txt" ] || return 0; [ -s "$D/net.pt" ] || die "no cooled network"
  [ "$(md5sum < "$H/spd_h2h_tera.py" | cut -c1-8)" = "${M76_MD5:-669386f3}" ] && [ "$(md5sum < "$H/spd_host.js" | cut -c1-8)" = "${M76_MD5_JS:-d1b10ac2}" ] || die "the match code is not the pinned one"
  [ "$(sum "$S/deduce/net.pt")" = "${M76_SIGHT:-7969697382c42b9d}" ] && [ "$(sum "$S/main7085/challenger/net.pt")" = "${M76_MAIN:-755cfc7b6568d298}" ] || die "not the registered opponents"
  ln -sfn "$S/deduce/net.pt" "$D/SIGHT.pt"; ln -sfn "$S/main7085/challenger/net.pt" "$D/MAIN7085.pt"
  export H2H_DIR=$H SPD_FASTENV_JS=$T/fastenv/js PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
  ok() { local f; f=$D/shards/$1/shard-$(printf %04d "$2").jsonl; [ -f "$f" ] && "$PY" "$C/score.py" shard "$f" "$D/net.pt" "$D/$1.pt" "$1" "$SP" 2> "$D/shards/$1/check-$2.txt"; }
  one() {  # OPPONENT SHARD
    local o=$D/shards/$1 a=$D/net.pt b=$D/$1.pt seed=9160401; ! ok "$1" "$2" || return 0; [ "$1" = SIGHT ] || seed=9160402
    [ $(($2 % 2)) = 0 ] || { a=$D/$1.pt; b=$D/net.pt; }
    "$PY" "$H/spd_h2h_tera.py" run --a "v2:$a,temperature=0.5" --b "v2:$b,temperature=0.5" --pairs "$SP" --shard "$2" --seed $seed --out "$o" --format gen9randombattle --workers 3 --v2-src "$T/src" --device cuda --progress 0 --overwrite > "$o/shard-$2.log" 2>&1 9>&-; }
  mkdir -p "$D"/shards/{SIGHT,MAIN7085}; k="$(sum "$D/net.pt") $NSH x $SP"; [ -s "$D/NETS" ] || echo "$k" > "$D/NETS"; [ "$(cat "$D/NETS")" = "$k" ] || die "the network or the numbers changed since the first shard"
  say "$k: start"
  for try in 1 2 3; do
    for k in $(seq 0 $((NSH - 1))); do for o in SIGHT MAIN7085; do while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n || true; done; one $o "$k" < /dev/null & done; done; wait
    n=0; for k in $(seq 0 $((NSH - 1))); do for o in SIGHT MAIN7085; do ok $o "$k" && n=$((n + 1)); done; done; say "try $try: $n of $((2 * NSH)) shards are whole"; [ $n -lt $((2 * NSH)) ] || break
  done; [ "$n" = $((2 * NSH)) ] || die "shards are missing: $(cat "$D"/shards/*/check-*.txt | tail -n 1 | cut -c1-300)"
  "$PY" "$C/score.py" score "$D" "$NSH" "$SP" > "$D/RESULT.tmp" 2> "$D/score.err" || die "scoring: $(cat "$D/RESULT.tmp" "$D/score.err" | tail -n 1)"
  mv "$D/RESULT.tmp" "$D/RESULT.txt"; say "$(tr '\n' ' ' < "$D/RESULT.txt")"; }

case $ME in keep|cool|match) $ME;; *) die "unknown";; esac
