#!/usr/bin/env bash
# a40.sh NOAUX_REHEARSE FOLLOW : the step of the A40 from 2026-12-30 on: ends the incumbent's games with the step that plays them, rehearses NOAUX while the card is free (its outcome does not stop the rest), then follow.sh wait. All from copies that nobody replaces.
set -u; ulimit -Su hard; S=/homes/fr1226/porygon-runs; H=$(hostname -s)
(flock 8) 8>> "$S/main7085/sight/lock-$H"
NX_END=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)} bash "$1" > "$S/noaux/rehearse.txt" 2>&1; echo "$(date -u +%FT%TZ) a40: NOAUX's rehearsal ended with $?: $(tail -n 1 "$S/noaux/rehearse.txt" | cut -c1-300)" | tee -a "$S/main7085/STATUS"
exec bash "$2" wait
