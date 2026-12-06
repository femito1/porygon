#!/usr/bin/env bash
# Run only as an overlap step inside the existing data-host A16 allocation.
# Interface: bash run-probe.sh NEW_RUN_DIR [PARENT_CHECKPOINT]
set -euo pipefail
if [[ -z ${K7_FROZEN_DRIVER:-} ]]; then
  frozen_driver=$(mktemp /tmp/k7-driver.XXXXXX)
  cp "$0" "$frozen_driver"
  export K7_FROZEN_DRIVER=1 K7_SOURCE_DIR
  K7_SOURCE_DIR=$(cd "$(dirname "$0")" && pwd)
  exec timeout --signal=TERM --kill-after=20s 7200 bash "$frozen_driver" "$@"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
OUT=${1:?new run directory required}
PARENT=${2:-$C/runs/r1/20261204-221108-1567826/G9q/checkpoints/ckpt_03935015913.pt}
PY=$C/bin/py-src-24c633f
test -n "${SLURM_JOB_ID:-}" || { echo 'Refusing outside Slurm allocation' >&2; exit 1; }
mkdir "$OUT"
started=$SECONDS
fail() {
  code=$?
  if [[ ! -s $OUT/VERDICT.txt ]]; then
    printf 'FAILED exit=%s\n' "$code" > "$OUT/FAILED"
    printf 'DECISION: FAILED\nSee logs; no scientific conclusion.\n' > "$OUT/VERDICT.txt"
    printf 'FAILED\n' > "$OUT/STATUS"
  fi
}
trap fail EXIT
trap 'exit 124' TERM INT
printf 'FREEZING\n' > "$OUT/STATUS"
mkdir "$OUT/code"
cp "$K7_SOURCE_DIR/k7_update_probe.py" "$K7_SOURCE_DIR/K7-STAGE0-PREREG.md" "$OUT/code/"
cp "$0" "$OUT/code/run-probe.sh"
cp "$PARENT" "$OUT/parent.pt"
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export PATH=/vol/bitbucket/fr1226/gloria/.node/bin:$PATH
export OMP_NUM_THREADS=1
ulimit -u 4096
sha256sum "$OUT/parent.pt" "$OUT/code/"* "$C/src-24c633f/porygon/v2/train.py" \
  "$C/src-24c633f/porygon/v2/model.py" "$C/src-24c633f/porygon/fastenv_v2.py" > "$OUT/MANIFEST.sha256"
git -C "$PORYGON_PS" rev-parse HEAD > "$OUT/SHOWDOWN_SHA"
printf '%s\n' "$PARENT" > "$OUT/PARENT_SOURCE"
digest=$(sha256sum "$OUT/parent.pt")
digest=${digest%% *}
chmod a-w "$OUT/parent.pt" "$OUT/code/"* "$OUT/MANIFEST.sha256" "$OUT/SHOWDOWN_SHA"
cd "$C"
printf 'SMOKE\n' > "$OUT/STATUS"
"$PY" -u "$OUT/code/k7_update_probe.py" --ckpt "$OUT/parent.pt" --sha256 "$digest" \
  --out "$OUT/smoke" --replicates 1 --rollout 2048 --heldout 2048 --epochs 1 \
  --arms 4096 8192 32768 --workers 3 --max-seconds 900 > "$OUT/smoke.log" 2>&1
printf 'OFFICIAL\n' > "$OUT/STATUS"
remaining=$((6900 - (SECONDS - started)))
((remaining > 0))
sha256sum --check "$OUT/MANIFEST.sha256" > "$OUT/manifest-check.log"
"$PY" -u "$OUT/code/k7_update_probe.py" --ckpt "$OUT/parent.pt" --sha256 "$digest" \
  --out "$OUT/official" --replicates 4 --rollout 40960 --heldout 40960 --epochs 3 \
  --arms 4096 8192 32768 --workers 3 --max-seconds "$remaining" > "$OUT/official.log" 2>&1
cp "$OUT/official/VERDICT.txt" "$OUT/VERDICT.txt"
printf 'COMPLETE\n' > "$OUT/STATUS"
