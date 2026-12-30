#!/bin/bash
#SBATCH --job-name=ws-rest
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/rest-%j.out
# The safety net of the queue (DECISION-7.md, section 4): submitted with --dependency=afterany:<job of job.sbatch>. It plays what is registered and still missing, from a copy of follow.sh of its own, and ends at once if every shard is there.
ulimit -Su hard; M=/homes/fr1226/porygon-runs/main7085; X=$M/run/follow-$SLURM_JOB_ID.sh; cp "$M/follow.sh" "$X" || exit 1
for try in $(seq 1 20); do bash "$X" more back 15 && exit 0; sleep 300; done; exit 1
