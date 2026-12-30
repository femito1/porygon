#!/bin/bash
#SBATCH --job-name=ws-rest
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/rest-%j.out
# The safety net of the queue (DECISION-7.md, section 4): submitted with --dependency=afterany:<job of job.sbatch>. It plays what is registered and still missing, from a copy of follow.sh of its own, and goes on at once if every shard is there.
ulimit -Su hard; M=/homes/fr1226/porygon-runs/main7085; X=$M/run/follow-$SLURM_JOB_ID.sh; cp "$M/follow.sh" "$X" || exit 1
ok=1; for try in $(seq 1 20); do bash "$X" more back 15 && { ok=0; break; }; sleep 300; done; [ $ok = 0 ] || exit 1
# then, one after the other, what waits for all registered matches: the cost of the pairs (scripts/netv2_pairgrad/PREREG.md, second number), and whether a small network foresees part of the luck (scripts/netv2_foresee/PREREG.md)
R=/homes/fr1226/porygon-runs; cp $R/pairgrad/time.sh $R/pairgrad/time-$SLURM_JOB_ID.sh && bash $R/pairgrad/time-$SLURM_JOB_ID.sh
cp $R/foresee/run.sh $R/foresee/run-$SLURM_JOB_ID.sh && bash $R/foresee/run-$SLURM_JOB_ID.sh 5
