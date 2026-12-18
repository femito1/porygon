# run_fork.sh : the RARE fork on the A40, run from runs/g9/INLINE_CMD while G9P4 is parked (it resumes by itself after this script ends).
# Steps (all logged to $D/STATUS): checks -> calibration (C) -> arm `rare` -> arm `control` -> finals published read-only, ARMS_DONE.
# Code: $D/tree = G9q's own src-24c633f + porygon/v2/rare.py + the --rare hook in porygon/v2/train.py (train-24c633f.patch), and G9q's fastenv/js.
# Recipe: G9q's (args stored in the start checkpoint S), with: --resume S, --total-steps S0 + STEPS, a fixed --seed, eval off (no new best_model, so the
# frozen pool stays the same for both arms), the pool = one pinned hard-link copy of G9q's pool per arm, A40 settings of G9P4 (8 workers, cache 512 + cpu 200).
set -u
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218
. $B/pkmnbot/common.sh  # PORYGON_PS = the November sets (as G9q), PORYGON_NODE
S=$D/S-ckpt.pt; S0=5385020676; S_SHA=90743d7fd5803e2a
STEPS=${RARE_STEPS:-64000000}; SEED=${RARE_SEED:-9121801}; BATCH=${RARE_BATCH:-64}; KAPPA=2.0
say() { echo "$(date -u +%FT%T) $*" | tee -a "$D/STATUS"; }
fail() { say "FAILED: $*"; echo "$(date -u +%FT%T) $*" >> "$D/FAILED"; exit 1; }
[ -e "$D/FAILED" ] && fail "a FAILED file exists"
[ "$(sha256sum "$S" | cut -c1-16)" = "$S_SHA" ] || fail "S checksum"
[ -s "$D/LABELS.txt" ] || fail "no frozen label list LABELS.txt"
while read -r f h; do [ "$(sha256sum "$f" | cut -c1-16)" = "$h" ] || fail "label file changed: $f"; done < "$D/LABELS.txt"
mkdir -p "$D/labels-frozen"; LIST=$(awk '{print $1}' "$D/LABELS.txt" | tr '\n' ' ')
# the trainer takes one glob: hard links of the frozen files in one directory
for f in $LIST; do ln -f "$f" "$D/labels-frozen/$(basename "$(dirname "$f")")-$(basename "$f")"; done
GLOB="$D/labels-frozen/*.jsonl"
[ -d "$D/pool-pinned" ] || fail "no pinned pool"
export PYTHONPATH=$D/tree/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
COMMON=(--format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448
  --rollout 40960 --batch-size 4096 --micro-batch 2048 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754
  --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap
  --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000
  --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt
  --guard-entropy-min 0.5 --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5
  --stacked-opp --snapshot-cache 512 --snapshot-cache-cpu 200 --snapshot-every 2500000 --checkpoint-every 5000000 --stall-seconds 900
  --eval-every 1000000000000 --grad-ratio-every 10 --resume "$S" --seed "$SEED" --rare "$GLOB" --rare-batch "$BATCH" --rare-kappa "$KAPPA")
arm() {  # arm NAME COEF TOTAL [extra args]: one lineage in $D/arms/NAME (run dir + its own hard-link copy of the pinned pool)
  local name=$1 coef=$2 total=$3; shift 3
  local r=$D/arms/$name
  [ -e "$r/final.pt" ] && { say "$name: final exists, skipped"; return 0; }
  mkdir -p "$r"; [ -d "$r/pool" ] || cp -al "$D/pool-pinned" "$r/pool" || fail "$name: pool copy"
  say "$name: start, coef $coef, to $total steps"
  "$PY" -u -m porygon.v2.train "${COMMON[@]}" --rare-coef "$coef" --total-steps "$total" --run-dir "$r/run" --pool-dir "$r/pool" "$@" > "$r/stdout.log" 2>&1
  local rc=$?
  say "$name: trainer ended with $rc; $(grep -c ' upd ' "$r/run/train.log" 2>/dev/null) updates; last: $(grep ' upd ' "$r/run/train.log" | tail -1 | cut -c1-120)"
  return $rc
}
say "start: S $S ($S_SHA), $(wc -l < "$D/LABELS.txt") label files, steps $STEPS, seed $SEED, batch $BATCH, kappa $KAPPA"
# 1. calibration: 12 updates with C = 1 measured every update; C = 0.10 x median(norm of PPO's gradient / norm of the rare gradient)
if [ ! -s "$D/C.txt" ]; then
  rm -rf "${D:?}/arms/calib"
  arm calib 1.0 $((S0 + 12 * 40960)) --grad-ratio-every 1 || true
  C=$(grep -o 'rgn [0-9.e+-]*/[0-9.e+-]*' "$D/arms/calib/run/train.log" | awk -F'[ /]' '$2 > 0 {print $3 / $2}' | sort -g | awk '{a[NR] = $1} END {if (NR >= 5) printf "%.4g", 0.10 * (NR % 2 ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2)}')
  [ -n "$C" ] || fail "calibration gave no gradient ratios"
  echo "$C" > "$D/C.txt"; say "calibration: C = $C ($(grep -c 'rgn [0-9]' "$D/arms/calib/run/train.log") measured updates)"
fi
C=$(cat "$D/C.txt")
# 2. the two arms, one after the other, from the same S, seed and pool
for spec in "rare $C" "control 0"; do
  set -- $spec
  arm "$1" "$2" $((S0 + STEPS)) || fail "$1: trainer failed"
  [ -s "$D/arms/$1/run/final_model.pt" ] || fail "$1: no final_model.pt"
  cp "$D/arms/$1/run/final_model.pt" "$D/arms/$1/final.pt" && chmod a-w "$D/arms/$1/final.pt"
  grep -q "GUARD\|guard trip" "$D/arms/$1/run/train.log" && say "$1: a guard line is in train.log (see the rule: collapse stop)"
done
say "ARMS_DONE: rare $(sha256sum "$D/arms/rare/final.pt" | cut -c1-16), control $(sha256sum "$D/arms/control/final.pt" | cut -c1-16)"
touch "$D/ARMS_DONE"
