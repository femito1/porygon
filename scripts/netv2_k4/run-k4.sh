#!/bin/bash
# K4 Stage 0. Overlap on the data host. Never an A30 or an A40.
set -uo pipefail
if [ -z "${K4_FROZEN:-}" ]; then
  cp "$0" "/tmp/k4-$$.sh"
  export K4_FROZEN=1
  exec bash "/tmp/k4-$$.sh"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
F=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
OUT=$C/runs/k4-s0
PY=$G/.venv/bin/python
SRC=$C/scripts/netv2_k4
PRE_MD5=196c7e485b2b3a07744a80ff866b59d0
DECIDE_MD5=1ec11b18317c53678c759106f8f9909e
HEADS_MD5=76e6d4d1cdd3212d4da7eba9c9a6cc33
RUN_MD5=02fa6198d5688a2848d34ec1ca9c203b
TEAMS_MD5=1cc6c797e954c61533f1a8154bff2a7b
CKPT=$C/runs/g9q-cd2030/final/02035041391.pt
CKPT_MD5=55940b3f79245514c8444bf57972487c
export PORYGON_GEN=9
export PORYGON_PS=$F/ps-2026-11
export NETV2_SRC=$C/src-24c633f
export PYTHONPATH=$G/.engine-gen9:$F/src${PYTHONPATH:+:$PYTHONPATH}
export PATH=$G/.node/bin:$PATH
export K4_JS=$F/fastenv/js
export K4_K2=$C/scripts/netv2_k2
export OMP_NUM_THREADS=1
ulimit -u 4096 2>/dev/null || true
mkdir -p "$OUT"
# The shared fastenv on this host is the 11-09 snapshot: FastEnv() has no
# dump_states or own_tera, and host.js cannot write the team check. Overlay the
# repo copies. With dump off and own_tera off, host.js keeps keepRequestJSON
# false and the battle rows match that snapshot. The checkpoint has no
# own_tera_visible flag, so the encoder is not switched.
ENV=$OUT/env
rm -rf "$ENV"
mkdir -p "$ENV/src/porygon" "$ENV/fastenv/js"
for x in "$F/src/porygon/"*; do
  b=$(basename "$x")
  if [ "$b" = "fastenv.py" ]; then
    cp "$SRC/runtime/fastenv.py" "$ENV/src/porygon/fastenv.py"
  else
    ln -s "$x" "$ENV/src/porygon/$b"
  fi
done
ln -s "$C/src-24c633f/porygon/v2" "$ENV/src/porygon/v2"
for x in "$F/fastenv/js/"*; do
  ln -s "$x" "$ENV/fastenv/js/$(basename "$x")"
done
rm -f "$ENV/fastenv/js/host.js" "$ENV/fastenv/js/dump.js"
cp "$SRC/runtime/host.js" "$ENV/fastenv/js/host.js"
cp "$SRC/runtime/dump.js" "$ENV/fastenv/js/dump.js"
[ -s "$ENV/src/porygon/fastenv.py" ] && [ -s "$ENV/fastenv/js/host.js" ] && [ -s "$ENV/fastenv/js/dump.js" ] || {
  echo "fastenv overlay missing"; exit 1; }
export PYTHONPATH=$ENV/src:$G/.engine-gen9:$F/src${PYTHONPATH:+:$PYTHONPATH}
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
[ "$(md "$SRC/K4-STAGE0-PREREG.md")" = "$PRE_MD5" ] || die "pre-registration md5"
[ "$(md "$SRC/k4_decide.py")" = "$DECIDE_MD5" ] || die "k4_decide.py md5"
[ "$(md "$SRC/k4_heads.py")" = "$HEADS_MD5" ] || die "k4_heads.py md5"
[ "$(md "$SRC/k4_run.py")" = "$RUN_MD5" ] || die "k4_run.py md5"
[ "$(md "$SRC/k4_teams.js")" = "$TEAMS_MD5" ] || die "k4_teams.js md5"
[ "$(md "$CKPT")" = "$CKPT_MD5" ] || die "cd@2030 md5"
mkdir -p "$OUT/code"
cp "$SRC/K4-STAGE0-PREREG.md" "$OUT/PREREG.md"
cp "$SRC/k4_decide.py" "$SRC/k4_heads.py" "$SRC/k4_run.py" "$SRC/k4_teams.js" "$SRC/test_k4.py" "$OUT/code/"
chmod a-w "$OUT/PREREG.md" "$OUT/code/k4_decide.py" "$OUT/code/k4_heads.py" "$OUT/code/k4_run.py" "$OUT/code/k4_teams.js"
say "unit tests"
if ! "$PY" -u "$OUT/code/test_k4.py" > "$OUT/unit.log" 2>&1; then
  say "UNIT FAILED (tail: $(tail -n 20 "$OUT/unit.log" | tr '\n' ' '))"
  exit 1
fi
say "self-check"
if ! "$PY" -u "$OUT/code/k4_run.py" --self-check --ckpt "$CKPT" --out "$OUT" > "$OUT/selfcheck.log" 2>&1; then
  say "SELF-CHECK FAILED (tail: $(tail -n 20 "$OUT/selfcheck.log" | tr '\n' ' '))"
  exit 1
fi
say "self-check passed"
say "smoke"
if ! "$PY" -u "$OUT/code/k4_run.py" --smoke --ckpt "$CKPT" --out "$OUT/smoke" > "$OUT/smoke.log" 2>&1; then
  say "SMOKE FAILED (tail: $(tail -n 20 "$OUT/smoke.log" | tr '\n' ' '))"
  exit 1
fi
if [ -s "$OUT/smoke/VERDICT.txt" ]; then
  say "smoke wrote a verdict"
  exit 1
fi
say "smoke done; official sample"
rm -f "$OUT/train.bin" "$OUT/test.bin" "$OUT/train.ids.json" "$OUT/test.ids.json" "$OUT/heads.pt"
"$PY" -u "$OUT/code/k4_run.py" --official --ckpt "$CKPT" --out "$OUT" \
  --seed 8281601 --train-rows 2000000 --epochs 3 --batch 4096 \
  --workers 4 --battles 1 --lr 7e-5 --rollouts 8 --rollout-n 40960 \
  > "$OUT/run.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s "$OUT/VERDICT.txt" ]; then
  fail "run rc $rc (tail: $(tail -n 20 "$OUT/run.log" | tr '\n' ' '))"
fi
[ -s "$OUT/VERDICT.txt" ] || fail "no verdict"
chmod a-w "$OUT/VERDICT.txt" "$OUT/metrics.json" 2>/dev/null || true
say "DONE: $(head -n 1 "$OUT/VERDICT.txt")"
