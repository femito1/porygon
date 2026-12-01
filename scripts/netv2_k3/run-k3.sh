#!/bin/bash
# K3 Stage 0. Overlap on the data host. Never A30 or A40.
set -uo pipefail
if [ -z "${K3_FROZEN:-}" ]; then
  cp "$0" "/tmp/k3-$$.sh"
  export K3_FROZEN=1
  exec bash "/tmp/k3-$$.sh"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
F=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
OUT=$C/runs/k3-s0
PY=$G/.venv/bin/python
SRC=$C/scripts/netv2_k3
PRE_MD5=a217c57d376083b33061e0b33b2c0fae
DECIDE_MD5=450b6bcc5d75beeac1e04a74df5b87ce
HEADS_MD5=e1b4f076ecf0e08195390c818aa5ebec
RUN_MD5=927b72dc121ad5bb6c6819e780ad490c
CKPT=$C/runs/g9q-cd2030/final/02035041391.pt
CKPT_MD5=55940b3f79245514c8444bf57972487c
export PORYGON_GEN=9
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export NETV2_SRC=$C/src-24c633f
export PYTHONPATH=$G/.engine-gen9:$F/src${PYTHONPATH:+:$PYTHONPATH}
export PATH=$G/.node/bin:$PATH
export OMP_NUM_THREADS=1
ulimit -u 4096 2>/dev/null || true
mkdir -p "$OUT"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
md() { md5sum < "$1" | cut -c1-32; }
fail() {
  say "FAILED: $*"
  if [ ! -s "$OUT/VERDICT.txt" ]; then printf 'DECISION: FAILED\n%s\n' "$*" > "$OUT/VERDICT.txt"; fi
  exit 1
}
trap 'if [ ! -s "$OUT/VERDICT.txt" ]; then printf "DECISION: FAILED\nstep killed before a verdict\n" > "$OUT/VERDICT.txt"; fi' TERM
say "start on $(hostname -s) job ${SLURM_JOB_ID:-?} step ${SLURM_STEP_ID:-?}"
say "gpu $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo none)"
if [ -s "$OUT/VERDICT.txt" ] || [ -s "$OUT/metrics.json" ]; then
  say "result already present"
  exit 0
fi
die() { say "$*"; exit 1; }
[ "$(md "$SRC/K3-STAGE0-PREREG.md")" = "$PRE_MD5" ] || die "pre-registration md5"
[ "$(md "$SRC/k3_decide.py")" = "$DECIDE_MD5" ] || die "k3_decide.py md5"
[ "$(md "$SRC/k3_heads.py")" = "$HEADS_MD5" ] || die "k3_heads.py md5"
[ "$(md "$SRC/k3_run.py")" = "$RUN_MD5" ] || die "k3_run.py md5"
[ "$(md "$CKPT")" = "$CKPT_MD5" ] || die "cd@2030 md5"
mkdir -p "$OUT/code"
cp "$SRC/K3-STAGE0-PREREG.md" "$OUT/PREREG.md"
cp "$SRC/k3_decide.py" "$SRC/k3_heads.py" "$SRC/k3_run.py" "$SRC/test_k3.py" "$OUT/code/"
chmod a-w "$OUT/PREREG.md" "$OUT/code/"k3_decide.py "$OUT/code/"k3_heads.py "$OUT/code/"k3_run.py
say "unit tests"
if ! "$PY" -u "$OUT/code/test_k3.py" > "$OUT/unit.log" 2>&1; then
  say "UNIT FAILED (tail: $(tail -n 20 "$OUT/unit.log" | tr '\n' ' '))"
  exit 1
fi
say "self-check"
if ! "$PY" -u "$OUT/code/k3_run.py" --self-check --ckpt "$CKPT" --out "$OUT" > "$OUT/selfcheck.log" 2>&1; then
  say "SELF-CHECK FAILED (tail: $(tail -n 20 "$OUT/selfcheck.log" | tr '\n' ' '))"
  exit 1
fi
say "self-check passed"
say "smoke"
if ! "$PY" -u "$OUT/code/k3_run.py" --smoke --ckpt "$CKPT" --out "$OUT/smoke" > "$OUT/smoke.log" 2>&1; then
  say "SMOKE FAILED (tail: $(tail -n 20 "$OUT/smoke.log" | tr '\n' ' '))"
  exit 1
fi
if [ -s "$OUT/smoke/VERDICT.txt" ]; then
  say "smoke wrote a verdict"
  exit 1
fi
say "smoke done; official sample"
rm -f "$OUT/train.bin" "$OUT/test.bin" "$OUT/train.ids.json" "$OUT/test.ids.json" \
  "$OUT/heads.pt" "$OUT/battles.npz" "$OUT/rank.jsonl"
"$PY" -u "$OUT/code/k3_run.py" --official --ckpt "$CKPT" --out "$OUT" \
  --seed 8281401 --train-rows 2000000 --epochs 3 --batch 4096 --rank-attempts 1000 \
  --workers 4 --battles 32 --lr 7e-5 --temperature 1.0 > "$OUT/run.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s "$OUT/VERDICT.txt" ]; then
  fail "run rc $rc (tail: $(tail -n 20 "$OUT/run.log" | tr '\n' ' '))"
fi
[ -s "$OUT/VERDICT.txt" ] || fail "no verdict"
chmod a-w "$OUT/VERDICT.txt" "$OUT/metrics.json" 2>/dev/null || true
say "DONE: $(head -n 1 "$OUT/VERDICT.txt")"
