#!/usr/bin/env bash
set -euo pipefail
ulimit -Su 4096
D=$1
P=/tmp/porygon-ppo-metrics.23BLaA
G=/vol/bitbucket/fr1226/gloria
printf '%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" > "$D/STEP"
date -u +%FT%TZ > "$D/STARTED"
echo PROFILING > "$D/STATUS"
trap 'rc=$?; if ((rc)); then echo "FAILED exit $rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
export PYTHONPATH="$P/src:$P" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/porygon-ppo-metrics.Bo4is1/inductor TRITON_CACHE_DIR=/tmp/porygon-ppo-metrics.Bo4is1/triton
export TORCHINDUCTOR_COMPILE_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cp "$D/profile-update.py" "$P/profile-update.py"
"$G/.venv/bin/python" -u "$P/profile-update.py" "$P" > "$P/PROFILE.json"
python3 -m json.tool "$P/PROFILE.json" > "$D/PROFILE.json"
date -u +%FT%TZ > "$D/FINISHED"
echo COMPLETE > "$D/STATUS"
