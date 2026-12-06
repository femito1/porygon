#!/usr/bin/env bash
# Archive only: no trainer, GPU, live-source edits, or existing-file deletion.
set -euo pipefail
D=${1:?prepared experiment directory}
[[ -n ${SLURM_JOB_ID:-} && ! -e $D/common-pool && ! -e $D/parent ]]
trap 'rc=$?; if ((rc)); then printf "FAILED exit=%s\n" "$rc" > "$D/setup/FAILED"; fi' EXIT
cd "$D/setup"
sha256sum --check MANIFEST.sha256 > manifest-check.log
printf 'ARCHIVING\n' > STATUS
mkdir "$D/parent"
cp /vol/bitbucket/fr1226/porygon-ws-netv2/runs/k7-actual-updates-20261206/parent.pt \
  "$D/parent/ckpt_03935015913.pt"
printf '%s  %s\n' ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3 \
  "$D/parent/ckpt_03935015913.pt" | sha256sum --check > parent-check.log
chmod a-w "$D/parent/ckpt_03935015913.pt"
timeout --signal=TERM --kill-after=15s 7200 \
  /vol/bitbucket/fr1226/gloria/.venv/bin/python -u code/freeze_pool.py \
  --catalog catalog.json --out "$D/common-pool"
[[ -f $D/common-pool/COMPLETE && ! -e $D/common-pool/FAILED ]]
sha256sum "$D/common-pool/manifest.json" > POOL_MANIFEST_SHA256
printf 'ARCHIVE-READY; no training launched\n' > RESULT.txt
printf 'COMPLETE\n' > STATUS
