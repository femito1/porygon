#!/bin/bash
# K2 Stage 0 driver. Run inside the data-host allocation, never on the login node and never on the A30.
# Frozen copy: the first invocation re-execs itself from /tmp so a later edit of this file cannot change the run.
set -uo pipefail
if [ -z "${K2_FROZEN:-}" ]; then
  cp "$0" "/tmp/k2-stage0-$$.sh"
  export K2_FROZEN=1
  exec bash "/tmp/k2-stage0-$$.sh"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
OUT=$C/runs/k2-stage0
PY=$C/bin/py-src-24c633f
SRC=$C/scripts/netv2_k2
PRE_MD5=1a0ac7746bac59a7dd2635baa9c60188
DECIDE_MD5=c745bd40cce6aeade21fd48640a297e7
PROJECT_MD5=bc3ea7220e58dc88c999ba24baf8c12e
PROBE_MD5=9b1d6d9528a3a92a555c7069374cae0c
CKPT=$C/runs/g9q-cd2030/final/02035041391.pt
CKPT_MD5=55940b3f79245514c8444bf57972487c
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export PATH=/vol/bitbucket/fr1226/gloria/.node/bin:$PATH
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
ulimit -u 4096
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
fail() {
  say "FAILED: $*"
  if [ ! -s "$OUT/VERDICT.txt" ]; then
    printf 'DECISION: FAILED\n%s\n' "$*" > "$OUT/VERDICT.txt"
  fi
  exit 1
}
trap 'if [ ! -s "$OUT/VERDICT.txt" ]; then printf "DECISION: FAILED\nstep killed before a verdict\n" > "$OUT/VERDICT.txt"; fi' TERM
md() { md5sum < "$1" | cut -c1-32; }
say "start on $(hostname -s) job ${SLURM_JOB_ID:-?} step ${SLURM_STEP_ID:-?}; driver $(md "$0"); nproc $(ulimit -u)"
say "gpu $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo none)"
if [ -s "$OUT/VERDICT.txt" ] || [ -s "$OUT/metrics.json" ]; then
  say "VERDICT or metrics already present: not running again"
  exit 0
fi
rm -f "$OUT/SMOKE-FAILED"
[ "$(md "$SRC/K2-STAGE0-PREREG.md")" = "$PRE_MD5" ] || fail "pre-registration md5"
[ "$(md "$SRC/decide.py")" = "$DECIDE_MD5" ] || fail "decide.py md5"
[ "$(md "$SRC/project.py")" = "$PROJECT_MD5" ] || fail "project.py md5"
[ "$(md "$SRC/k2_batch_probe.py")" = "$PROBE_MD5" ] || fail "k2_batch_probe.py md5"
[ "$(md "$CKPT")" = "$CKPT_MD5" ] || fail "cd@2030 md5 $(md "$CKPT")"
mkdir -p "$OUT/code" "$OUT/smoke"
chmod u+w "$OUT/PREREG.md" "$OUT/code/"*.py 2>/dev/null || true
cp "$SRC/K2-STAGE0-PREREG.md" "$OUT/PREREG.md"
cp "$SRC/decide.py" "$SRC/project.py" "$SRC/k2_batch_probe.py" "$OUT/code/"
[ "$(md "$OUT/PREREG.md")" = "$PRE_MD5" ] || fail "copied pre-registration md5"
[ "$(md "$OUT/code/decide.py")" = "$DECIDE_MD5" ] || fail "copied decide.py md5"
[ "$(md "$OUT/code/project.py")" = "$PROJECT_MD5" ] || fail "copied project.py md5"
[ "$(md "$OUT/code/k2_batch_probe.py")" = "$PROBE_MD5" ] || fail "copied probe md5"
chmod a-w "$OUT/PREREG.md" "$OUT/code/"*.py
say "hashes locked; smoke (1 x 2048, not used by the decision)"
"$PY" -u "$OUT/code/k2_batch_probe.py" --ckpt "$CKPT" --out "$OUT/smoke" \
  --rollouts 1 --rollout 2048 --epochs 1 --workers 3 --seed 8281101 \
  > "$OUT/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  say "SMOKE FAILED rc $rc (tail: $(tail -n 8 "$OUT/smoke.log" | tr '\n' ' '))"
  echo "$(date -u +%FT%TZ) smoke failed" > "$OUT/SMOKE-FAILED"
  exit 1
fi
say "smoke done; official run (8 x 40960, 3 epochs)"
"$PY" -u "$OUT/code/k2_batch_probe.py" --ckpt "$CKPT" --out "$OUT" --official \
  --rollouts 8 --rollout 40960 --epochs 3 --workers 3 --seed 8281101 \
  > "$OUT/probe.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s "$OUT/VERDICT.txt" ]; then
  fail "probe rc $rc (tail: $(tail -n 8 "$OUT/probe.log" | tr '\n' ' '))"
fi
[ -s "$OUT/VERDICT.txt" ] || fail "official run ended without VERDICT.txt"
chmod a-w "$OUT/VERDICT.txt" "$OUT/metrics.json" 2>/dev/null || true
say "DONE: $(head -n 1 "$OUT/VERDICT.txt")"
