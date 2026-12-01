#!/bin/bash
set -euo pipefail
C=/vol/bitbucket/fr1226/porygon-ws-netv2
U=fr1226
MIN_LEFT=129600
mkdir -p "$C/logs" "$C/runs/k4-s0"
exec 9>"$C/logs/k4-arm.lock"
flock -n 9 || { echo "arm already in progress"; exit 0; }
if squeue -s -u "$U" | grep -q 'nv2-k4s0'; then
  echo "K4 step is already running"
  exit 0
fi
if [ -s "$C/runs/k4-s0/VERDICT.txt" ] || [ -s "$C/runs/k4-s0/metrics.json" ]; then
  echo "K4 already has a result"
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
  echo "no data-host job with 36 h left"
  exit 1
fi
gpu=$(srun --jobid="$best" --overlap --ntasks=1 -c 1 --gres=gpu:1 --mem=1G --time=00:02:00 \
  nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "data-host $best gpu: $gpu"
if printf '%s\n' "$gpu" | grep -Eq '(^|[^A-Za-z0-9])A[34]0([^0-9]|$)'; then
  echo "refusing to arm on $gpu"
  exit 1
fi
echo "submitting on data-host job $best ($((bl / 3600)) h left)"
setsid nohup srun --jobid="$best" --overlap --ntasks=1 -c 8 --gres=gpu:1 --mem=40G --time=40:00:00 -J nv2-k4s0 \
  bash "$C/scripts/netv2_k4/run-k4.sh" \
  > "$C/logs/k4-s0.out" 2>&1 < /dev/null &
echo "srun pid $!"
