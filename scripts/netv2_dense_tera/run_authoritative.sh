#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${DENSE_PARITY_FROZEN:-} ]]; then
  export DENSE_PARITY_FROZEN=1
  copy=$(mktemp /tmp/dense-parity.XXXXXX)
  cp "$0" "$copy"
  exec timeout --signal=TERM --kill-after=15s 1800 bash "$copy" "$@"
fi
OUT=${1:?prepared run directory}
C=/vol/bitbucket/fr1226/porygon-ws-netv2
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
[[ -n ${SLURM_JOB_ID:-} && -d $OUT/code/src && ! -e $OUT/VERDICT.txt ]]
fail() { local rc=$?; if [[ ! -s $OUT/VERDICT.txt ]]; then printf 'DECISION: FAILED\nexit=%s\n' "$rc" > "$OUT/VERDICT.txt"; printf 'FAILED\n' > "$OUT/STATUS"; printf '%s\n' "$rc" > "$OUT/FAILED"; fi; }
trap fail EXIT
trap 'exit 124' TERM INT
grep -q 'DECISION: MECHANICS-PASS' "$C/runs/k8-outer-mechanics-20261206/VERDICT.txt"
export PYTHONPATH=$OUT/code/src
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export PATH=/vol/bitbucket/fr1226/gloria/.node/bin:$PATH
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
ulimit -u 4096
SCRIPT=$OUT/code/scripts/netv2_dense_tera/authoritative_parity.py
printf 'SMOKE\n' > "$OUT/STATUS"
sha256sum --check "$OUT/MANIFEST.sha256" > "$OUT/manifest-check.log"
"$PY" -u "$SCRIPT" --out "$OUT/smoke" --steps 2 --seed 82634060 > "$OUT/smoke.log" 2>&1
for seed in 82634061 82634062; do
  printf 'OFFICIAL seed=%s\n' "$seed" > "$OUT/STATUS"
  "$PY" -u "$SCRIPT" --out "$OUT/seed-$seed" --steps 1000 --seed "$seed" --official > "$OUT/seed-$seed.log" 2>&1
done
printf 'DECISION: PARITY-PASS\nTwo fixed samples passed; no training or strength claim.\n' > "$OUT/VERDICT.txt"
printf 'COMPLETE\n' > "$OUT/STATUS"
