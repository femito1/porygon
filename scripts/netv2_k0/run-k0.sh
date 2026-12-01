#!/bin/bash
# K0 diagnostic. Overlap on the data host. Never A30 or A40.
set -uo pipefail
if [ -z "${K0_FROZEN:-}" ]; then
  cp "$0" "/tmp/k0-$$.sh"
  export K0_FROZEN=1
  exec bash "/tmp/k0-$$.sh"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
F=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
D=/vol/bitbucket/fr1226/porygon-ws-data
OUT=$C/runs/k0-s0
PY=$G/.venv/bin/python
SRC=$C/scripts/netv2_k0
K1=$C/scripts/netv2_k1
PRE_MD5=cff8ba3e29a34cf11d7e1ef0d9cb5637
DECIDE_MD5=10907bb9827d4a9dcc25e6311115d7f7
RUN_MD5=4a9a564d0f20744f971d87a033c1b96c
REPAIR_MD5=bd2237d4585b24495f39b3ac9fed074c
PUBLIC_MD5=d34c62c821cde816a4b3befb58666c9d
AUDIT_MD5=01ec119219ec1ec94306f28ce56089aa
K1_DECIDE_MD5=84934a00816ac594b7ac45bdb2fd444c
K1_REPAIR_DECIDE_MD5=cf2a806dbc4c0abb1da23ddd7d34c45e
CKPT=$C/runs/g9q-cd2030/final/02035041391.pt
CKPT_MD5=55940b3f79245514c8444bf57972487c
RECS="$D/datasets/searchlabels/records/gen9randombattle/part-0000[67].jsonl.gz"
export PORYGON_GEN=9
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export NETV2_SRC=$C/src-24c633f
export K1_FASTENV_SCRIPTS=$F/scripts/fastenv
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
say "start on $(hostname -s) job ${SLURM_JOB_ID:-?} step ${SLURM_STEP_ID:-?}; nproc $(ulimit -u)"
say "gpu $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo none)"
if [ -s "$OUT/VERDICT.txt" ] || [ -s "$OUT/metrics.json" ]; then
  say "result already present"
  exit 0
fi
die() { say "$*"; exit 1; }
[ "$(md "$SRC/K0-PREREG.md")" = "$PRE_MD5" ] || die "pre-registration md5"
[ "$(md "$SRC/k0_decide.py")" = "$DECIDE_MD5" ] || die "k0_decide.py md5"
[ "$(md "$SRC/k0_run.py")" = "$RUN_MD5" ] || die "k0_run.py md5"
[ "$(md "$K1/k1_repair.py")" = "$REPAIR_MD5" ] || die "k1_repair.py md5"
[ "$(md "$K1/k1_public.py")" = "$PUBLIC_MD5" ] || die "k1_public.py md5"
[ "$(md "$K1/k1_audit.py")" = "$AUDIT_MD5" ] || die "k1_audit.py md5"
[ "$(md "$K1/decide.py")" = "$K1_DECIDE_MD5" ] || die "decide.py md5"
[ "$(md "$K1/repair_decide.py")" = "$K1_REPAIR_DECIDE_MD5" ] || die "repair_decide.py md5"
[ "$(md "$CKPT")" = "$CKPT_MD5" ] || die "cd@2030 md5"
mkdir -p "$OUT/code"
cp "$SRC/K0-PREREG.md" "$OUT/PREREG.md"
cp "$SRC/k0_decide.py" "$SRC/k0_run.py" "$K1/k1_repair.py" "$K1/k1_public.py" "$K1/k1_audit.py" \
  "$K1/decide.py" "$K1/repair_decide.py" "$OUT/code/"
chmod a-w "$OUT/PREREG.md" "$OUT/code/"*.py
say "self-check: one fixed-turn decision classifies"
if ! "$PY" -u "$OUT/code/k0_run.py" --self-check --ckpt "$CKPT" --records "$RECS" --out "$OUT" \
    > "$OUT/selfcheck.log" 2>&1; then
  say "SELF-CHECK FAILED (tail: $(tail -n 20 "$OUT/selfcheck.log" | tr '\n' ' '))"
  exit 1
fi
say "self-check passed"
say "smoke"
"$PY" -u "$OUT/code/k0_run.py" --ckpt "$CKPT" --records "$RECS" --out "$OUT/smoke" \
  --decisions 1 --workers 2 > "$OUT/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  say "SMOKE FAILED rc $rc (tail: $(tail -n 20 "$OUT/smoke.log" | tr '\n' ' '))"
  exit 1
fi
say "smoke done; official 200 decisions"
"$PY" -u "$OUT/code/k0_run.py" --ckpt "$CKPT" --records "$RECS" --out "$OUT" --official \
  --decisions 200 --workers 4 --seed 8281301 > "$OUT/audit.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s "$OUT/VERDICT.txt" ]; then
  fail "audit rc $rc (tail: $(tail -n 20 "$OUT/audit.log" | tr '\n' ' '))"
fi
[ -s "$OUT/VERDICT.txt" ] || fail "no verdict"
chmod a-w "$OUT/VERDICT.txt" "$OUT/metrics.json" "$OUT/rows.jsonl" 2>/dev/null || true
say "DONE: $(head -n 1 "$OUT/VERDICT.txt")"
