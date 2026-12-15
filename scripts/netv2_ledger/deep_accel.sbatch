#!/bin/bash
# DEEP workers on the long/training quota:  sbatch -p long -c 24 deep_accel.sbatch DIR WORKERS
#SBATCH --job-name=ws-netv2-deep
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/deep-%j.out
ulimit -Su hard
D=$1; echo "$(hostname) cpus=$SLURM_CPUS_ON_NODE"
until [ -e "$D/GO" ]; do sleep 20; done
bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D" screen 15 "$2"
until [ -e "$D/tasks-confirm.txt" ] || [ -e "$D/STOP" ]; do sleep 30; done
[ -e "$D/STOP" ] || bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D" confirm 15 "$2"
