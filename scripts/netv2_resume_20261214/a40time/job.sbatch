#!/bin/bash
#SBATCH --job-name=ws-a40-bf16
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/resume-20261214/a40time/job.out
set -euo pipefail
ulimit -Su hard
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/resume-20261214/a40time; G=/vol/bitbucket/fr1226/gloria
S=$(mktemp -d /tmp/porygon-a40time.XXXXXX)
trap 'rc=$?; rm -rf "$S"; if ((rc)); then echo "FAILED exit $rc" > "$D/STATUS"; fi' EXIT
echo RUNNING > "$D/STATUS"; date -u +%FT%TZ > "$D/STARTED"; hostname
(cd "$D" && sha256sum -c SOURCE.sha256)
tar -xzf "$D/source.tar.gz" -C "$S"
cp /vol/bitbucket/fr1226/porygon-ws-fastenv/nets/g9q-cd-2035.04M.pt "$S/focal.pt"
echo "de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6  $S/focal.pt" | sha256sum -c -
nvidia-smi --query-gpu=name,driver_version,utilization.gpu --format=csv
SITE=$(dirname "$(readlink -f "$G/.venv/lib/python3.12/site-packages/torch")")
( cd "$SITE" && timeout 900 find torch triton nvidia -name '*.so*' -size +1M -exec cat {} + > /dev/null ) || true
export PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_CACHE_DIR=$S/inductor TRITON_CACHE_DIR=$S/triton
cd "$S"
"$G/.venv/bin/python" -u -m scripts.profile_augmented_attention docs/council/sessions/2026-12-06-codex/evidence/deferred-update-metrics \
  "$S/focal.pt" --transitions 40960 --epochs 3 --pairs 5 --skip-flash > "$S/out.json"
cp "$S/out.json" "$D/ATTENTION.json"; date -u +%FT%TZ > "$D/FINISHED"; echo COMPLETE > "$D/STATUS"
