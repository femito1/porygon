#!/bin/bash
#SBATCH --job-name=ws-main7600
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=1-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/main7600-%j.out
# PREREG.md: the cooldown (about 3.5 hours on a T4) and the two raw matches. Runs a private copy. Finished steps stay, so a second job goes on where the first one ended.
ulimit -Su hard; t=$(mktemp /tmp/main7600.XXXX) && cp /homes/fr1226/porygon-runs/main7600/code/run.sh "$t" && bash "$t" cool && bash "$t" match; rc=$?; rm -f "$t"; exit $rc
