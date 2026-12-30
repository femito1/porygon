#!/bin/bash
#SBATCH --job-name=ws-helper
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --exclude=dove02,dove03,dove04
#SBATCH --output=/homes/fr1226/porygon-runs/logs/helper-%j.out
# The T4 that was free since 12-30 15:00Z. SIZE's two finals and dove02 need all 64 cores, so this job ends at 22:00Z (its time limit is given when it is submitted); no new shard is begun in its last 40 minutes. No successor.
# Not on dove02: play.sh knows a player by its machine's name, and that machine plays the same folders already. Not beside SIZE's trainings, whose time is counted.
ulimit -Su hard; bash /homes/fr1226/porygon-runs/main7085/run/helper-1.sh 8 $(($(date -ud "2026-12-30 22:00" +%s) - 2400))
