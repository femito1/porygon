#!/bin/bash
#SBATCH --job-name=ws-promote
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/promote-%j.out
# sbatch --dependency=afterany:MATCH promote.sbatch CHECK : promote.sh on a card of its own, as soon as the match's job has ended. Ends at once if there is no verdict or the match does not ask for more.
ulimit -Su hard
t=$(mktemp /tmp/promote.XXXX) && cp /homes/fr1226/porygon-runs/promote/promote.sh "$t" && bash "$t" "$1"; rc=$?; rm -f "$t"; exit $rc
