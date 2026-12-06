#!/usr/bin/env bash
# Prepared immutable code + manifest; run only in the existing data-host allocation.
set -euo pipefail
OUT=${1:?prepared smoke directory}
C=/vol/bitbucket/fr1226/porygon-ws-netv2
[[ -n ${SLURM_JOB_ID:-} && -d $OUT/code/src && ! -e $OUT/results ]]
trap 'rc=$?; if ((rc)); then printf "FAILED exit=%s\n" "$rc" > "$OUT/FAILED"; fi' EXIT
cd "$OUT"
sha256sum --check MANIFEST.sha256 > manifest-check.log
export PYTHONPATH=$OUT/code/src
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export PATH=/vol/bitbucket/fr1226/gloria/.node/bin:$PATH
export OMP_NUM_THREADS=1
ulimit -u 4096
timeout --signal=TERM --kill-after=40s 1800 \
  /vol/bitbucket/fr1226/gloria/.venv/bin/python -u \
  "$OUT/code/scripts/netv2_dense_tera/training_smoke.py" \
  --parent "$C/runs/k7-actual-updates-20261206/parent.pt" --out "$OUT/results"
