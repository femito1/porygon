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
# then stage 1 of counterfactual policy learning (scripts/netv2_pairgrad/PREREG.md), which waits for all registered matches
P=/homes/fr1226/porygon-runs/pairgrad; cp $P/run.sh $P/run-$SLURM_JOB_ID.sh && bash $P/run-$SLURM_JOB_ID.sh 5
