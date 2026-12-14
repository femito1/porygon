#!/usr/bin/env bash
set -euo pipefail
ulimit -Su 4096
D=$1
G=/vol/bitbucket/fr1226/gloria
P=/tmp/porygon-ppo-metrics.23BLaA
S=$(mktemp -d /tmp/porygon-attention.XXXXXX)
printf '%s\n' "$S" > "$D/SCRATCH"
printf '%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" > "$D/STEP"
date -u +%FT%TZ > "$D/STARTED"
echo RUNNING > "$D/STATUS"
trap 'rc=$?; if ((rc)); then echo "FAILED exit $rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
(cd "$D" && sha256sum -c SOURCE.sha256)
tar -xzf "$D/source.tar.gz" -C "$S"
export PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/porygon-ppo-metrics.Bo4is1/inductor TRITON_CACHE_DIR=/tmp/porygon-ppo-metrics.Bo4is1/triton
export TORCHINDUCTOR_COMPILE_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$S"
"$G/.venv/bin/python" -u -m scripts.profile_augmented_attention \
    docs/council/sessions/2026-12-06-codex/evidence/deferred-update-metrics "$P/focal.pt" > "$S/ATTENTION.json"
python3 -m json.tool "$S/ATTENTION.json" > "$D/ATTENTION.json"
date -u +%FT%TZ > "$D/FINISHED"
echo COMPLETE > "$D/STATUS"
