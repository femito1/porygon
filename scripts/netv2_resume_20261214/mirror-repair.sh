#!/usr/bin/env bash
# Replacement for a dead mirror loop inside a running trainer job. Run as an overlap step of that job:
#   srun --jobid=J --overlap --ntasks=1 --cpus-per-task=1 --gres=none bash mirror-repair.sh LOCAL_RUN JOB_DIR ARM PREV_POOL TRAIN_PID
# Copies resumable state first, then the snapshot pool (hard-linking files already in PREV_POOL). Never deletes.
ulimit -Su hard
set -uo pipefail
L=$1 D=$2 ARM=$3 PREV=$4 PID=$5
exec 9> "$(dirname "$L")/.mirror-repair.lock"; flock -n 9 || { echo "already running"; exit 1; }
say() { printf '%(%FT%TZ)T %s\n' -1 "$*"; }
once() {
  rsync -a --exclude 'pool/' --exclude '*.tmp' "$L/" "$D/" && say "state ok: $(ls -t "$D/$ARM/checkpoints" | head -1)" || { say "state FAILED"; return 1; }
  rsync -a --exclude '*.tmp' --link-dest="$PREV" "$L/$ARM/pool/" "$D/$ARM/pool/" && say "pool ok: $(ls "$D/$ARM/pool" | wc -l) files" || { say "pool FAILED"; return 1; }
}
export TZ=UTC
while kill -0 "$PID" 2>/dev/null; do once; sleep 600 & wait $!; done
say "trainer $PID gone: stopping (the job script does the final mirror)"
