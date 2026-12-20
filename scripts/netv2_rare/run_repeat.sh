#!/usr/bin/env bash
# run_repeat.sh : REPEAT-PREREG.md, the `rare` arm of run_fork.sh with another seed, as a step of a job that trains nothing else (A16, 8 cores). First waits until no `third` step runs.
# Files in council/rare-20261218/repeat: STATUS, run/, pool/, final.pt and DONE, or FAILED. The same script continues a run that was cut off (from run/final_model.pt, else its last checkpoint).
set -u; ulimit -Su hard
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218; R=$D/repeat; mkdir -p "$R"
. $B/pkmnbot/common.sh
S=$D/S-ckpt.pt; S0=5385020676; ROLLOUT=40960; N=$((S0 + 64000000)); SEED=9121802; C=$(cat "$D/C.txt"); END=${REPEAT_END:-2026-12-23T08:30:00Z}
say() { echo "$(date -u +%FT%TZ) ${SLURM_JOB_ID:-} $*" | tee -a "$R/STATUS"; }
fail() { say "FAILED: $*"; echo "$*" > "$R/FAILED"; exit 1; }
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; export PYTHONPATH=$D/tree/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
[ ! -e "$R/DONE" ] && [ ! -e "$R/FAILED" ] || { say "DONE or FAILED exists: nothing to do"; exit 0; }
exec 9> "$R/lock"; flock -n 9 || { echo "already running" >&2; exit 1; }
while squeue -s -h -u "$USER" -o %j </dev/null | grep -qx third; do sleep 60; done
[ "$(sha256sum "$S" | cut -c1-16)" = 90743d7fd5803e2a ] && [ "$C" = 0.01424 ] || fail "start network or weight"
while read -r f h; do [ "$(sha256sum "$f" | cut -c1-16)" = "$h" ] || fail "lesson file changed: $f"; done < "$D/LABELS.txt"
[ "$(ls "$D"/labels-frozen/*.jsonl | sort)" = "$(awk '{print $1}' "$D/LABELS.txt" | sort)" ] || fail "lesson files that are not listed"
from=$S
if [ -e "$R/run" ]; then  # cut off: continue from the furthest saved state, in a new run folder, with the same pool
  best=0; for f in "$R"/run*/final_model.pt "$R"/run*/checkpoints/ckpt_*.pt; do [ -f "$f" ] || continue; n=$(steps_of "$f"); [ "$n" -gt "$best" ] && { best=$n; from=$f; }; done
  [ "$best" -gt "$S0" ] || from=$S
  mv "$R/run" "$R/run-$(date -u +%d%H%M)" || fail "move"; from=$(ls "$R"/run-*/"${from#"$R"/run*/}" 2>/dev/null | tail -1); [ -n "$from" ] || from=$S
else
  [ "$(cd "$D/pool-pinned" && find . -type f | sort | xargs ls -l | awk '{print $5, $9}')" = "$(cat "$D/POOL_MANIFEST.txt")" ] || fail "pinned pool differs"
  cp -al "$D/pool-pinned" "$R/pool" || fail "pool copy"
fi
H=$(awk -v s=$(( $(date -u -d "$END" +%s) - $(date -u +%s) )) 'BEGIN {printf "%.2f", s / 3600}')
say "start from $from ($(steps_of "$from")) to $N, seed $SEED, coef $C, at most $H h, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $(hostname)"
"$PY" -u -m porygon.v2.train --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
  --rollout $ROLLOUT --batch-size 4096 --micro-batch 2048 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
  --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
  --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
  --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
  --guard-entropy-min 0.5 --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
  --stacked-opp --snapshot-cache 160 --snapshot-cache-cpu 400 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900 \
  --eval-every 1000000000000 --grad-ratio-every 10 --resume "$from" --seed $SEED --rare "$D/labels-frozen/*.jsonl" --rare-batch 64 --rare-kappa 2.0 \
  --rare-coef "$C" --total-steps $N --max-hours "$H" --run-dir "$R/run" --pool-dir "$R/pool" >> "$R/stdout.log" 2>&1
rc=$?; got=$(steps_of "$R/run/final_model.pt"); say "trainer ended with $rc at $got steps"
[ ! -e "$R/run/GUARD_TRIPPED" ] || fail "guard tripped: $(head -c 300 "$R/run/GUARD_TRIPPED")"
[ "$got" -ge "$N" ] || { say "CUT OFF at $got: run the script again to continue"; exit 1; }
[ "$rc" = 0 ] && [ "$got" -lt $((N + ROLLOUT + 8192)) ] || fail "exit $rc, final at $got"
cp "$R/run/final_model.pt" "$R/final.tmp" && chmod a-w "$R/final.tmp" && mv "$R/final.tmp" "$R/final.pt" || fail "publish"
say "DONE $(sha256sum "$R/final.pt" | cut -c1-16) at $got"; touch "$R/DONE"
