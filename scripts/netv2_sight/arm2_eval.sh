#!/usr/bin/env bash
# arm2_eval.sh : look 2. Waits for each cooled network, then plays its contrasts with eval.sh. A step (named sighteval) of an allocation that trains nothing.
# It reads no score. Finished shards are kept: start it again in the next job if this one ends first. One at a time.
set -uo pipefail; ulimit -Su hard
W=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$W/council/sight-20261220
exec 9> "$D/eval/arm2.lock"; flock -n 9 || { echo "already running"; exit 1; }
say() { echo "$(date -u +%FT%TZ) arm2: $*" | tee -a "$D/eval/STATUS"; }
export SIGHT_PAR=${SIGHT_PAR:-2} SIGHT_WORKERS=${SIGHT_WORKERS:-4}
await() { until [ -e "$D/$1" ]; do [ ! -e "$D/FAILED" ] && [ ! -e "$D/STOP" ] || { say "the training ended without $1: no look 2"; exit 3; }; sleep 60; done; }
play() { [ -e "$D/eval/$1/RESULT.txt" ] || bash "$D/eval.sh" "$1" 9>&- || exit 1; }
say "armed on $(hostname), $SIGHT_PAR x $SIGHT_WORKERS workers"
await g9p4.pt; await sight-cd.pt; play look2b-sight
await blind-cd.pt; play look2a; play look2b-blind; say "done"
