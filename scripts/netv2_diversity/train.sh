#!/usr/bin/env bash
# train.sh BLOCKS : PREREG.md, the training runs of blocks 1..BLOCKS. Several jobs may run it at once: each takes the next run that nobody works on, until none is left.
# train.sh smoke   : a short H run in smoke/ that measures speed and memory and checks the pool; it is never played.
# Files in council/diversity-20261220: STATUS, pools/{O,H,S}, runs/bNN-ARM/{run,pool,stdout.log,final.pt,DONE|FAILED,lock}.
set -u; ulimit -Su hard
B=/vol/bitbucket/fr1226/porygon-ws-netv2; R0=$B/council/rare-20261218; D=$B/council/diversity-20261220; mkdir -p "$D/runs"
. $B/pkmnbot/common.sh
S=$R0/S-ckpt.pt; S0=5385020676; LEN=20000000; ROLLOUT=40960; ME=${SLURM_JOB_ID:?}
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; export PYTHONPATH=$R0/tree/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date -u +%FT%TZ) $ME $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
sum() { sha256sum "$1" | cut -d' ' -f1; }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
declare -A NET=([H]=$B/pkmnbot/P4.pt [S]=$B/runs/g9s-parked/final_model.pt) SHA=([H]=48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d [S]=f0cacfd680b28b0a151f2d4860d4f91e6a175825aff28574d30e4f25fe376e1d)
pools() { # the three pinned pools: O as it is; H and S with one network under the 13 names best-*.pt, each a file of its own
  local a f
  [ ! -e "$D/pools/READY" ] || return 0
  rm -rf "${D:?}/pools"; mkdir -p "$D/pools"
  [ "$(cd "$R0/pool-pinned" && find . -type f | sort | xargs ls -l | awk '{print $5, $9}')" = "$(cat "$R0/POOL_MANIFEST.txt")" ] || die "pinned pool differs"
  for a in O H S; do
    cp -al "$R0/pool-pinned" "$D/pools/$a" || die "pool copy"
    if [ "$a" != O ]; then
      [ "$(sum "${NET[$a]}")" = "${SHA[$a]}" ] || die "network of $a"
      for f in "$D/pools/$a"/frozen/best-*.pt; do rm "$f" && cp "${NET[$a]}" "$f" && chmod 644 "$f" || die "slot $f"; done
    fi
    [ "$(ls "$D/pools/$a"/frozen/best-*.pt | wc -l)" = 13 ] && [ "$(ls "$D/pools/$a/frozen" | wc -l)" = 14 ] || die "slots of $a"
    (cd "$D/pools/$a/frozen" && sha256sum *.pt) > "$D/pools/$a.sha256"
  done
  [ "$(cd "$R0/pool-pinned" && find . -type f | sort | xargs ls -l | awk '{print $5, $9}')" = "$(cat "$R0/POOL_MANIFEST.txt")" ] || die "the pinned pool was changed"
  touch "$D/pools/READY"
}

train() { # DIR ARM SEED STEPS : one run, or the rest of it
  local r=$1 a=$2 seed=$3 n=$4 from=$S best=0 f k rc got
  if pool_fault "$r"; then  # the trainer checks the pool before it writes that update's checkpoint, so no file of this run is trusted: all aside, from S again
    k=$r/fault-$(date -u +%d%H%M%S); mkdir "$k" && mv "$r"/run* "$k/" && rm -rf "${r:?}/pool" || return 1; say "$(basename "$r"): pool fault, from the start again"; fi
  if collapsed "$r"; then publish "$r" "$a"; return; fi  # it collapsed before, and the job ended before the network was published
  if [ -e "$r/run" ]; then  # cut off or crashed: from the last regular checkpoint (final_model.pt may hold half an update), without the snapshots made after it
    best=$S0
    for f in "$r"/run*/checkpoints/ckpt_*.pt; do [ -f "$f" ] || continue; k=$(steps_of "$f"); [ "$k" -gt "$best" ] && { best=$k; from=$f; }; done
    k=run-$(date -u +%d%H%M%S); mv "$r/run" "$r/$k" || return 1; from=${from/"$r/run/"/"$r/$k/"}
    for f in "$r"/pool/[0-9]*.pt; do k=$(basename "$f" .pt); [ "$((10#$k))" -le "$best" ] || rm "$f" || return 1; done
  else
    rm -rf "${r:?}/pool"; cp -al "$D/pools/$a" "$r/pool" || return 1
  fi
  (cd "$r/pool/frozen" && sha256sum --quiet -c "$D/pools/$a.sha256") || { say "$(basename "$r"): pool files differ"; return 1; }
  say "$(basename "$r"): from $(basename "$from") at $(steps_of "$from") to $n, seed $seed, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${SLURM_CPUS_ON_NODE:-?} cores, $(hostname -s)"
  "$PY" -u -m porygon.v2.train --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
    --rollout $ROLLOUT --batch-size 4096 --micro-batch 2048 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
    --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
    --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
    --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
    --guard-entropy-min 0.5 --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
    --stacked-opp --snapshot-cache 96 --snapshot-cache-cpu 464 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900 \
    --eval-every 1000000000000 --grad-ratio-every 0 --resume "$from" --seed "$seed" --rare "$R0/labels-frozen/*.jsonl" --rare-batch 64 --rare-kappa 2.0 \
    --rare-coef 0 --total-steps "$n" --run-dir "$r/run" --pool-dir "$r/pool" >> "$r/stdout.log" 2>&1 </dev/null  # it keeps descriptor 9: the run stays locked while the trainer lives, even if this script dies
  rc=$?; got=$(steps_of "$r/run/final_model.pt")
  if pool_fault "$r" || { ! collapsed "$r" && { [ "$rc" != 0 ] || [ -e "$r/run/GUARD_TRIPPED" ] || [ "$got" -lt "$n" ] || [ "$got" -ge $((n + ROLLOUT + 8192)) ]; }; }; then
    say "$(basename "$r"): exit $rc at $got steps, not finished $(head -c 200 "$r/run/GUARD_TRIPPED" 2>/dev/null)"; return 1; fi
  publish "$r" "$a"
}

pool_fault() { # a pool alarm in any run so far, also when a later guard overwrote its marker
  grep -qE 'GUARD TRIPPED: pool|POOL ALARM' "$1"/run*/train.log 2>/dev/null || grep -q '^pool' "$1"/run*/GUARD_TRIPPED 2>/dev/null || ls "$1"/run*/POOL_ALARM >/dev/null 2>&1; }

collapsed() { grep -qE '^(collapse: |entropy > )' "$1/run/GUARD_TRIPPED" 2>/dev/null; }  # the registered collapse stops only; a pool alarm is a fault, not a result

publish() { # DIR ARM
  local r=$1 a=$2 got; got=$(steps_of "$r/run/final_model.pt"); [ "$got" -gt "$S0" ] || return 1
  (cd "$r/pool/frozen" && sha256sum --quiet -c "$D/pools/$a.sha256") || { say "$(basename "$r"): the pool's frozen files changed during the run"; return 1; }
  ! collapsed "$r" || say "$(basename "$r"): GUARD TRIPPED at $got ($(head -c 200 "$r/run/GUARD_TRIPPED")): this network is the run's final (PREREG.md)"
  cp "$r/run/final_model.pt" "$r/final.tmp" && chmod a-w "$r/final.tmp" && mv "$r/final.tmp" "$r/final.pt" || return 1
  say "$(basename "$r"): DONE $(sum "$r/final.pt" | cut -c1-16) at $got; realised mix $(grep -o ' mix [0-9./]*' "$r/run/train.log" | awk '{split($2, m, "/"); for (i = 1; i <= 4; i++) t[i] += m[i]; k++} END {if (k) printf "self %.3f frozen %.3f snapshot %.3f bots %.3f", t[1]/k, t[2]/k, t[3]/k, t[4]/k}')"
  touch "$r/DONE"
}

take() { # sets b, a, r to the next run that is not finished and that nobody trains; its lock (descriptor 9) is held until this script takes another one or ends
  local i arms=(O H S)
  for ((b = 1; b <= $1; b++)); do for i in 0 1 2; do
    a=${arms[$(((b - 1 + i) % 3))]}; r=$D/runs/$(printf 'b%02d-%s' "$b" "$a"); mkdir -p "$r"
    exec 9> "$r/lock"; flock -n 9 || continue
    [ -e "$r/DONE" ] || [ -e "$r/FAILED" ] || return 0
  done; done; exec 9>&-; return 1
}

[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "Tesla T4" ] && [ "$(env -u OMP_NUM_THREADS nproc)" = 12 ] || die "not one Tesla T4 and 12 cores: $(nvidia-smi --query-gpu=name --format=csv,noheader | xargs), $(env -u OMP_NUM_THREADS nproc)"
[ "$(sum "$S" | cut -c1-16)" = 90743d7fd5803e2a ] || die "start network"
exec 8> "$D/lock" && flock 8 && pools; exec 8>&-; [ -e "$D/pools/READY" ] || die "no pools"
if [ "$1" = smoke ]; then r=$D/smoke; rm -rf "${r:?}"; mkdir -p "$r"; train "$r" H 9122199 $((S0 + 12 * ROLLOUT)); exit; fi
while take "$1"; do
  if ! train "$r" "$a" $((9122100 + b)) $((S0 + LEN)); then
    echo "$(date -u +%FT%TZ) $ME" >> "$r/attempts"; [ "$(wc -l < "$r/attempts")" -lt 3 ] || { touch "$r/FAILED"; say "$(basename "$r"): FAILED three times, needs a person"; }
    sleep 60
  fi
done
[ "$(ls "$D"/runs/b*/DONE 2>/dev/null | wc -l)" -lt $((3 * $1)) ] || say "ALL $1 BLOCKS TRAINED"
