#!/bin/bash
#SBATCH --job-name=ws-noaux
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/noaux-%j.out
# NOAUX (PREREG.md) in a job of its own on the A40: the shared disk takes no new file, so the start by runs/g9/INLINE_CMD can not be written (2026-12-30). Alone on the card, like its control.
# Afterwards the card is kept for two hours for the next work: ~/porygon-runs/noaux/next.sh, if somebody puts it there.
ulimit -Su hard; O=/homes/fr1226/porygon-runs/noaux
bash $O/tree/scripts/netv2_noaux/train.sh; echo "$(date -u +%FT%TZ) train.sh ended with $?"
for _ in $(seq 120); do [ ! -s $O/next.sh ] || { cp $O/next.sh $O/next-$SLURM_JOB_ID.sh; exec bash $O/next-$SLURM_JOB_ID.sh; }; sleep 60; done
