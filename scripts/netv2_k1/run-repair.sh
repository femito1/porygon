#!/bin/bash
# K1 repair Stage 0. Overlap on the data host. Never A30 or A40.
set -uo pipefail
if [ -z "${K1_FROZEN:-}" ]; then
  cp "$0" "/tmp/k1-repair-$$.sh"
  export K1_FROZEN=1
  exec bash "/tmp/k1-repair-$$.sh"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
F=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
D=/vol/bitbucket/fr1226/porygon-ws-data
OUT=$C/runs/k1-repair-s0
PY=$G/.venv/bin/python
SRC=$C/scripts/netv2_k1
PRE_MD5=13df05a780a58dd82327f1d239288262
REPAIR_DECIDE_MD5=cf2a806dbc4c0abb1da23ddd7d34c45e
PUBLIC_MD5=d34c62c821cde816a4b3befb58666c9d
REPAIR_MD5=bd2237d4585b24495f39b3ac9fed074c
AUDIT_MD5=01ec119219ec1ec94306f28ce56089aa
DECIDE_MD5=84934a00816ac594b7ac45bdb2fd444c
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
rm -f "$OUT/SMOKE-FAILED"
die() { say "$*"; exit 1; }
[ "$(md "$SRC/K1-REPAIR-PREREG.md")" = "$PRE_MD5" ] || die "pre-registration md5"
[ "$(md "$SRC/repair_decide.py")" = "$REPAIR_DECIDE_MD5" ] || die "repair_decide.py md5"
[ "$(md "$SRC/k1_public.py")" = "$PUBLIC_MD5" ] || die "k1_public.py md5"
[ "$(md "$SRC/k1_repair.py")" = "$REPAIR_MD5" ] || die "k1_repair.py md5"
[ "$(md "$SRC/k1_audit.py")" = "$AUDIT_MD5" ] || die "k1_audit.py md5"
[ "$(md "$SRC/decide.py")" = "$DECIDE_MD5" ] || die "decide.py md5"
[ "$(md "$CKPT")" = "$CKPT_MD5" ] || die "cd@2030 md5"
mkdir -p "$OUT/code" "$OUT/smoke"
chmod u+w "$OUT/PREREG.md" "$OUT/code/"*.py 2>/dev/null || true
cp "$SRC/K1-REPAIR-PREREG.md" "$OUT/PREREG.md"
cp "$SRC/repair_decide.py" "$SRC/k1_public.py" "$SRC/k1_repair.py" "$SRC/k1_audit.py" "$SRC/decide.py" "$OUT/code/"
chmod a-w "$OUT/PREREG.md" "$OUT/code/"*.py
say "self-check: belief state and censored leaf ignore a bench permutation"
if ! "$PY" -u "$OUT/code/k1_repair.py" --self-check --records "$RECS" --out "$OUT" > "$OUT/selfcheck.log" 2>&1; then
  say "SELF-CHECK FAILED (tail: $(tail -n 20 "$OUT/selfcheck.log" | tr '\n' ' '))"
  exit 1
fi
say "self-check passed"
say "smoke"
"$PY" -u "$OUT/code/k1_repair.py" --ckpt "$CKPT" --records "$RECS" --out "$OUT/smoke" \
  --decisions 1 --perms 1 --worlds 2 --beliefs 2 --inv-per 2 \
  --post-decisions 1 --post-per 1 --workers 2 \
  > "$OUT/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  say "SMOKE FAILED rc $rc (tail: $(tail -n 30 "$OUT/smoke.log" | tr '\n' ' '))"
  echo "$(date -u +%FT%TZ) smoke failed" > "$OUT/SMOKE-FAILED"
  exit 1
fi
say "smoke done; official posterior (2000 decisions) then invariance (400 decisions, 8 permutations, 8 worlds, 4 beliefs)"
"$PY" -u "$OUT/code/k1_repair.py" --ckpt "$CKPT" --records "$RECS" --out "$OUT" --official \
  --decisions 400 --perms 8 --worlds 8 --beliefs 4 --inv-per 2 \
  --post-decisions 2000 --post-per 6 --workers 4 --seed 8281207 --post-seed 8281208 \
  > "$OUT/audit.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s "$OUT/VERDICT.txt" ]; then
  fail "audit rc $rc (tail: $(tail -n 30 "$OUT/audit.log" | tr '\n' ' '))"
fi
[ -s "$OUT/VERDICT.txt" ] || fail "no verdict"
chmod a-w "$OUT/VERDICT.txt" "$OUT/metrics.json" "$OUT/rows.jsonl" "$OUT/posterior_rows.jsonl" 2>/dev/null || true
say "DONE: $(head -n 1 "$OUT/VERDICT.txt")"
