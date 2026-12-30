#!/bin/bash
#SBATCH --job-name=ws-main7085
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/main7085-%j.out
# MAIN7085 (PREREG.md) on dove02 after the reference games: a short rehearsal of the cooldown, the incumbent's games from the end of the list, the challenger's cooldown, its games, then help with what follow.sh has prepared. No score is computed here.
ulimit -Su hard; M=/homes/fr1226/porygon-runs/main7085; X=$M/challenger.sh
bash "$X" keep > /dev/null 2>&1 & # one is enough, wherever it runs
until [ -e "$M/sight/REGISTRATION.sha256" ]; do sleep 60; done
[ -e "$M/rehearsal/PASSED" ] || timeout 5400 bash "$X" rehearse || echo "$(date -u +%FT%TZ) the rehearsal of the cooldown FAILED" | tee -a "$M/STATUS"
bash "$M/code/scripts/netv2_main7085/play.sh" "$M/sight" back 15 || exit 1
[ -e "$M/challenger/REGISTRATION.sha256" ] || bash "$X" cool || exit 1
bash "$M/code/scripts/netv2_main7085/play.sh" "$M/challenger" front 15 || exit 1
until grep -qE "follow wait .*(all games are there|CLOSED, slower|STOPPED)" "$M/STATUS"; do bash "$M/follow.sh" more back 15; sleep 300; done  # helps with TERASEARCH or SIXTURNS, whichever the A40 has prepared
