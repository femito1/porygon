#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${K8_FROZEN:-} ]]; then
  export K8_SOURCE_DIR="$(cd "$(dirname "$0")" && pwd)" K8_FROZEN=1
  k8_driver=$(mktemp /tmp/k8-driver.XXXXXX)
  cp "$0" "$k8_driver"
  exec timeout --signal=TERM --kill-after=20s 7200 bash "$k8_driver" "$@"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
OUT=${1:?absolute new run directory}
K7=$C/runs/k7-actual-updates-20261206
PY=$C/bin/py-src-24c633f
[[ -n ${SLURM_JOB_ID:-} ]]
mkdir "$OUT"
fail() { local rc=$?; if [[ ! -s $OUT/VERDICT.txt ]]; then printf 'DECISION: FAILED\nexit=%s; inspect logs\n' "$rc" > "$OUT/VERDICT.txt"; printf 'FAILED\n' > "$OUT/STATUS"; printf '%s\n' "$rc" > "$OUT/FAILED"; fi; }
trap fail EXIT
trap 'exit 124' TERM INT
printf 'FREEZING\n' > "$OUT/STATUS"
started=$SECONDS
mkdir "$OUT/code"
cp "$K8_SOURCE_DIR/PREREG.md" "$0" "$OUT/code/"
cp "$K7/code/k7_update_probe.py" "$OUT/code/"
cp "$K7/parent.pt" "$OUT/parent.pt"
parent_sha=ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3
runner_sha=328f657f3dbdaf691a0d82476904832da3731718315e151b6d92b233748eb50f
[[ $(sha256sum "$OUT/parent.pt" | cut -d' ' -f1) == "$parent_sha" ]]
[[ $(sha256sum "$OUT/code/k7_update_probe.py" | cut -d' ' -f1) == "$runner_sha" ]]
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export PATH=/vol/bitbucket/fr1226/gloria/.node/bin:$PATH
export OMP_NUM_THREADS=1
ulimit -u 4096
sha256sum "$OUT/parent.pt" "$OUT/code/"* "$C/src-24c633f/porygon/v2/train.py" "$C/src-24c633f/porygon/v2/model.py" "$C/src-24c633f/porygon/fastenv_v2.py" > "$OUT/MANIFEST.sha256"
git -C "$PORYGON_PS" rev-parse HEAD > "$OUT/SHOWDOWN_SHA"
chmod a-w "$OUT/parent.pt" "$OUT/code/"* "$OUT/MANIFEST.sha256" "$OUT/SHOWDOWN_SHA"
printf 'SMOKE\n' > "$OUT/STATUS"
"$PY" -u "$OUT/code/k7_update_probe.py" --ckpt "$OUT/parent.pt" --sha256 "$parent_sha" --out "$OUT/smoke" --seed 82722061 --replicates 1 --rollout 4096 --heldout 4096 --epochs 1 --arms 4096 --rollout-blocks 4 --workers 3 --max-seconds 900 > "$OUT/smoke.log" 2>&1
for blocks in 1 4; do
  printf 'OFFICIAL blocks=%s\n' "$blocks" > "$OUT/STATUS"
  remaining=$((6900 - (SECONDS - started)))
  ((remaining > 0))
  sha256sum --check "$OUT/MANIFEST.sha256" > "$OUT/manifest-check-$blocks.log"
  "$PY" -u "$OUT/code/k7_update_probe.py" --ckpt "$OUT/parent.pt" --sha256 "$parent_sha" --out "$OUT/blocks-$blocks" --seed 82622061 --replicates 4 --rollout 40960 --heldout 40960 --epochs 3 --arms 4096 --rollout-blocks "$blocks" --workers 3 --max-seconds "$remaining" > "$OUT/blocks-$blocks.log" 2>&1
done
printf 'DECISION: MECHANICS-PASS\nBoth conditions completed; no strength claim, no automatic training launch.\n' > "$OUT/VERDICT.txt"
printf 'COMPLETE\n' > "$OUT/STATUS"
