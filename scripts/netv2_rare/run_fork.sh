# run_fork.sh : the RARE fork on the A40, run as `bash run_fork.sh` from runs/g9/INLINE_CMD while G9P4 is parked (it resumes by itself after this script ends).
# Steps (logged to $D/STATUS): checks -> calibration (C) -> arm `rare` -> arm `control` -> both finals checked and published, ARMS_DONE. Any failure: $D/FAILED, exit 1.
# Code: $D/tree = G9q's own src-24c633f + porygon/v2/rare.py + the --rare hook in porygon/v2/train.py (train-24c633f.patch), and G9q's fastenv/js.
# Recipe: G9q's (args stored in the start checkpoint S) with: --resume S, --total-steps S0 + STEPS, a fixed --seed, eval off (no new best_model enters the frozen
# pool), the A40 settings of G9P4 (8 workers, cache 512 + cpu 200), --max-hours so that each trainer saves before the allocation ends. Both arms start from one
# pinned pool (checked against POOL_MANIFEST.txt) and, as G9q, add snapshots of themselves to it every 2.5M steps (Codex R64: the pools diverge by design).
set -u
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218
. $B/pkmnbot/common.sh  # PORYGON_PS = the November sets (as G9q), PORYGON_NODE
S=$D/S-ckpt.pt; S0=5385020676; S_SHA=90743d7fd5803e2a; ROLLOUT=40960
STEPS=${RARE_STEPS:-64000000}; SEED=${RARE_SEED:-9121801}; BATCH=${RARE_BATCH:-64}; KAPPA=2.0
END=${RARE_END:-2026-12-20T07:30:00Z}  # every trainer saves and stops before this (the A40 allocation ends 12-20 09:00Z)
say() { echo "$(date -u +%FT%T) $*" | tee -a "$D/STATUS"; }
fail() { say "FAILED: $*"; echo "$(date -u +%FT%T) $*" >> "$D/FAILED"; exit 1; }
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
export PYTHONPATH=$D/tree/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
hours_left() { echo $(( ($(date -u -d "$END" +%s) - $(date -u +%s)) / 36 )) | awk '{printf "%.2f", $1 / 100}'; }

[ -e "$D/FAILED" ] && fail "a FAILED file exists"
[ -e "$D/ARMS_DONE" ] && { say "ARMS_DONE exists: nothing to do"; exit 0; }
[ "$(sha256sum "$S" | cut -c1-16)" = "$S_SHA" ] || fail "S checksum"
[ "$(steps_of "$S")" = "$S0" ] || fail "S counters"
# labels: exactly the frozen files, unchanged
[ -s "$D/LABELS.txt" ] || fail "no frozen label list LABELS.txt (freeze.sh)"
while read -r f h; do [ "$(sha256sum "$f" | cut -c1-16)" = "$h" ] || fail "frozen label file changed: $f"; done < "$D/LABELS.txt"
[ "$(ls "$D"/labels-frozen/*.jsonl | sort)" = "$(awk '{print $1}' "$D/LABELS.txt" | sort)" ] || fail "labels-frozen holds files that are not in LABELS.txt"
GLOB="$D/labels-frozen/*.jsonl"
# pool: the pinned copy as listed
[ "$(cd "$D/pool-pinned" && find . -type f | sort | xargs ls -l | awk '{print $5, $9}')" = "$(cat "$D/POOL_MANIFEST.txt")" ] || fail "pinned pool differs from POOL_MANIFEST.txt"
[ "$(ls "$D/pool-pinned/frozen" | wc -l)" = 14 ] || fail "pinned pool: not 14 frozen nets"

COMMON=(--format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448
  --rollout $ROLLOUT --batch-size 4096 --micro-batch 2048 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754
  --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap
  --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000
  --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt
  --guard-entropy-min 0.5 --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5
  --stacked-opp --snapshot-cache 512 --snapshot-cache-cpu 200 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900
  --eval-every 1000000000000 --grad-ratio-every 10 --resume "$S" --seed "$SEED" --rare "$GLOB" --rare-batch "$BATCH" --rare-kappa "$KAPPA")

arm() {  # arm NAME COEF TOTAL [extra args]: one lineage from S in $D/arms/NAME (run dir + its own hard-link copy of the pinned pool); an earlier attempt is moved aside
  local name=$1 coef=$2 total=$3; shift 3
  local r=$D/arms/$name
  if [ -e "$r" ]; then mv "$r" "$D/arms/$name.attempt-$(date -u +%H%M%S)" || fail "$name: cannot move the earlier attempt"; fi
  mkdir -p "$r" && cp -al "$D/pool-pinned" "$r/pool" || fail "$name: pool copy"
  say "$name: start, coef $coef, to $total steps, max $(hours_left) h"
  "$PY" -u -m porygon.v2.train "${COMMON[@]}" --rare-coef "$coef" --total-steps "$total" --max-hours "$(hours_left)" --run-dir "$r/run" --pool-dir "$r/pool" "$@" > "$r/stdout.log" 2>&1
  local rc=$? got
  got=$(steps_of "$r/run/final_model.pt")
  say "$name: trainer ended with $rc at $got steps; $(grep -c ' upd ' "$r/run/train.log" 2>/dev/null) updates; guard lines: $(grep -ci 'guard' "$r/run/train.log" 2>/dev/null)"
  [ -e "$r/run/GUARD_TRIPPED" ] && fail "$name: a guard tripped ($(head -c 300 "$r/run/GUARD_TRIPPED")): the registered collapse stop, no endpoint"
  [ "$rc" = 0 ] || fail "$name: trainer exit $rc"
  [ "$got" -ge "$total" ] && [ "$got" -lt $((total + ROLLOUT + 8192)) ] || fail "$name: final at $got steps, not the target $total (an early stop is no endpoint)"
}

say "start: S $S ($S_SHA), $(wc -l < "$D/LABELS.txt") label files, steps $STEPS, seed $SEED, batch $BATCH, kappa $KAPPA, end $END"
# 1. calibration: from S with C = 1, every update measured, to S0 + 12 rollouts; C = 0.10 x median(norm of PPO's gradient / norm of the rare gradient)
if [ ! -s "$D/C.txt" ]; then
  arm calib 1.0 $((S0 + 12 * ROLLOUT)) --grad-ratio-every 1
  C=$(grep -o 'rgn [^ ]*' "$D/arms/calib/run/train.log" | awk -F'[ /]' '$2 + 0 > 0 && $3 + 0 > 0 && $2 != "nan" && $3 != "nan" {print $3 / $2}' | sort -g \
      | awk '{a[NR] = $1} END {if (NR >= 10) printf "%.4g", 0.10 * (NR % 2 ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2)}')
  [ -n "$C" ] || fail "calibration: fewer than 10 updates with finite positive gradient norms"
  echo "$C" > "$D/C.txt"; say "calibration: C = $C ($(grep -c 'rgn [0-9]' "$D/arms/calib/run/train.log") measured updates)"
fi
C=$(cat "$D/C.txt")
awk -v c="$C" 'BEGIN {exit !(c + 0 > 0 && c + 0 < 1000)}' || fail "C.txt holds no usable value: $C"
# 2. the two arms, one after the other, from the same S, seed and pinned pool
arm rare "$C" $((S0 + STEPS))
arm control 0 $((S0 + STEPS))
# 3. publish both finals read-only, atomically, then ARMS_DONE
for a in rare control; do
  cp "$D/arms/$a/run/final_model.pt" "$D/arms/$a/final.tmp" && chmod a-w "$D/arms/$a/final.tmp" && mv "$D/arms/$a/final.tmp" "$D/arms/$a/final.pt" || fail "$a: publish"
done
say "ARMS_DONE: rare $(sha256sum "$D/arms/rare/final.pt" | cut -c1-16) at $(steps_of "$D/arms/rare/final.pt"), control $(sha256sum "$D/arms/control/final.pt" | cut -c1-16) at $(steps_of "$D/arms/control/final.pt")"
touch "$D/ARMS_DONE"
