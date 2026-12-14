#!/usr/bin/env bash
set -euo pipefail
ulimit -Su 4096
D=$1
G=/vol/bitbucket/fr1226/gloria
F=/vol/bitbucket/fr1226/porygon-ws-fastenv/nets/g9q-cd-2035.04M.pt
S=$(mktemp -d /tmp/porygon-ppo-metrics.XXXXXX)
trap 'rc=$?; if ((rc)); then printf "FAILED exit %d\n" "$rc" > "$D/STATUS"; fi' EXIT
cd "$D"
date -u +%FT%TZ > STARTED
printf '%s\n' "${SLURM_JOB_ID}.${SLURM_STEP_ID}" > STEP
printf '%s\n' "$S" > SCRATCH
echo PREFLIGHT > STATUS
sha256sum -c SOURCE.sha256
cp source.tar.gz "$S"
tar -xzf "$S/source.tar.gz" -C "$S"
cp "$F" "$S/focal.pt"
printf '%s\n' 'de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6  focal.pt' | (cd "$S" && sha256sum -c -)
cd "$S"
export PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/porygon-ppo-metrics.Bo4is1/inductor TRITON_CACHE_DIR=/tmp/porygon-ppo-metrics.Bo4is1/triton
export TORCHINDUCTOR_COMPILE_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$D/GPU"
echo BENCHMARK > "$D/STATUS"

"$G/.venv/bin/python" -u -c 'import faulthandler,runpy; faulthandler.dump_traceback_later(120, repeat=True); print("Benchmark interpreter ready", flush=True); runpy.run_module("scripts.compare_v2_update_metrics", run_name="__main__")'  docs/council/sessions/2026-12-06-codex/evidence/deferred-update-metrics "$S/focal.pt" \
    --n 40960 --batch 4096 --micro-batch 2048 --epochs 3 --pairs 5 --compile-damage --no-bf16 --deterministic-parity > "$S/raw.log"
cp "$S/raw.log" "$D/raw.log"
python3 - "$S/raw.log" > "$D/GPU.json" <<'PY'
import json, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
data = json.loads(text[text.index('{\n  "platform"'):])
assert data['identical_model_optimizer_and_diagnostic_metrics']
assert (len(data['seconds']['eager']) == len(data['seconds']['deferred']) == 5)
data['compiled_damage_fallbacks'] = text.count('using eager')
print(json.dumps(data, indent=2))
PY
date -u +%FT%TZ > "$D/FINISHED"
echo COMPLETE > "$D/STATUS"
