#!/bin/bash
#SBATCH --job-name=ws-halfrate
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/halfrate-%j.out
# HALFRATE (PREREG.md) in a job of its own on the A40, if the job that holds the card now ends too early for it. Alone on the card, like its control. Goes on from its newest checkpoint.
ulimit -Su hard; bash /homes/fr1226/porygon-runs/halfrate/tree/scripts/netv2_halfrate/train.sh; echo "$(date -u +%FT%TZ) train.sh ended with $?"
