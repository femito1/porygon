#!/bin/bash
# Submit K2 Stage 0 as an overlap step on the running data-host job. Does not touch the A30 or the A40.
set -euo pipefail
C=/vol/bitbucket/fr1226/porygon-ws-netv2
U=fr1226
MIN_LEFT=21600
if squeue -s -u "$U" | grep -q 'nv2-k2s0'; then
  echo "K2 stage 0 step is already running"
  exit 0
fi
if [ -s "$C/runs/k2-stage0/VERDICT.txt" ] || [ -s "$C/runs/k2-stage0/metrics.json" ]; then
  echo "K2 stage 0 already has a result in runs/k2-stage0"
  exit 0
fi
now=$(date +%s)
best=""
bl=0
while read -r j e; do
  [ -n "$j" ] || continue
  l=$(( $(date -d "$e" +%s 2>/dev/null || echo 0) - now ))
  if [ "$l" -ge "$MIN_LEFT" ] && [ "$l" -gt "$bl" ]; then best=$j; bl=$l; fi
done < <(squeue -h -u "$U" -n ws-data-host -t RUNNING -o "%i %e")
if [ -z "$best" ]; then
  echo "no running ws-data-host job with at least 6 h left"
  exit 1
fi
mkdir -p "$C/logs" "$C/runs/k2-stage0"
echo "submitting on data-host job $best ($((bl / 3600)) h left)"
setsid nohup srun --jobid="$best" --overlap --ntasks=1 -c 4 --gres=gpu:1 --mem=20G --time=18:00:00 -J nv2-k2s0 \
  bash "$C/scripts/netv2_k2/run-probe.sh" \
  > "$C/logs/k2-stage0.out" 2>&1 < /dev/null &
echo "srun pid $!"
