#!/bin/bash
# Extra CPUs for the council lanes of 2026-12-15 (VALUEFIT2, then FPDEPLOY), on the long/training quota that nothing else uses. Ends when no work is left.
#   sbatch -p long -c 24 accel.sbatch COUNCIL_DIR WORKERS K
#SBATCH --job-name=ws-netv2-accel
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/accel-%j.out
set -uo pipefail
ulimit -Su hard
C=$1; A=$C/vf2-20261215; B=$C/fpdeploy-20261215
echo "$(hostname) cpus=$SLURM_CPUS_ON_NODE"
grep -qs '^COMPLETE\|^FAILED\|^STOPPED' "$A/STATUS" || bash "$A/code/scripts/netv2_ledger/vf2_worker.sh" "$A" "$2"
echo "$(date -u +%FT%TZ) value lane over: $(cat "$A/STATUS")"
# then Foul Play blocks that no other lane has taken
[ -e "$B/LANES" ] || exit 0
LANE=$(hostname -s)-$SLURM_JOB_ID K=$3 bash "$B/code/scripts/netv2_ledger/fpdeploy_run.sh" "$B"; rc=$?
echo "$(date -u +%FT%TZ) Foul Play lane ended with $rc"; exit $rc
