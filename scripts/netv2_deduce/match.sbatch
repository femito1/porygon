#!/bin/bash
#SBATCH --job-name=ws-deduce
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/deduce-%j.out
# sbatch match.sbatch all|help : one T4 of the match (MATCH-PREREG.md). Runs a private copy of the driver. Finished steps and shards stay, so a second job goes on where the first one ended.
ulimit -Su hard
t=$(mktemp /tmp/deduce-match.XXXX) && cp /homes/fr1226/porygon-runs/deduce-match-new/match.sh "$t" && bash "$t" "$1" 12; rc=$?; rm -f "$t"; exit $rc
