#!/usr/bin/env bash
# memwatch.sh LOCAL RUNS : started by netv2.env in the jobs of the main line, one for each job. /tmp is memory on dipper, so the opponent pool counts against the job's limit together with the programs; the job was killed for it
# five times since 2026-12-06. Every five minutes it writes what cannot be given back into LOCAL/run/mem.log; at two readings in a row within 8 GiB of the limit (88 of 96) the trainer saves and starts again in the same job.
# Once only: another restart needs a reading below the line first. (Codex's decision of 2026-12-28.)
ulimit -Su hard 2>/dev/null; L=$1 R=$2; exec 9> "$L/.memwatch.lock"; flock -n 9 || exit 0
C=${MW_CGROUP:-/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup | grep -oE '.*job_[0-9]+')}; G=1073741824 K=${MW_KEEP:-$HOME/porygon-runs/sighted/ckpt}
log() { echo "$(date -u +%FT%TZ) $*" >> "$L/run/mem.log"; }
get() { awk -v k="$1" '$1 == k {print $2}' "$C/memory.stat"; }
max=$(cat "$C/memory.max") || exit 1; case $max in *[!0-9]*|"") log "no limit: nothing to watch"; exit 0;; esac
line=$((max - 8 * G)); over=0 armed=1; log "limit $((max / G)) GiB, restart at $((line / G)) GiB"
while [ -d "$L/run" ]; do
  a=$(get anon) s=$(get shmem) k=$(( $(get slab_unreclaimable) + $(get kernel_stack) + $(get pagetables) )); u=$((a + s + k))
  log "programs $((a / 1048576)) files $((s / 1048576)) kernel $((k / 1048576)) MiB, room $(( (max - u) / 1048576 )) MiB"
  n=$(ls -t "$L"/run/*/checkpoints/ckpt_*.pt 2>/dev/null | head -n 1); m=$K/$(basename "${n:-none}")  # the newest two checkpoints outside this machine and the shared disk, which is often full
  if [ -n "$n" ] && [ ! -e "$m" ]; then mkdir -p "$K" && cp -p "$n" "$m.tmp" && cmp -s "$n" "$m.tmp" && mv "$m.tmp" "$m" && ls -t "$K"/ckpt_*.pt | tail -n +3 | xargs -r rm -f || { rm -f "$m.tmp"; log "no copy of $(basename "$n") on the home disk"; }; fi
  if [ $u -lt $line ]; then over=0 armed=1; else over=$((over + 1)); fi
  if [ $over -ge 2 ]; then
    if [ $armed = 0 ]; then [ $((over % 12)) != 2 ] || log "still above the line after a restart: no other one"
    elif [ "${LOCAL_RESTART:-}" = 1 ] && touch "$L/restart" || touch "$R/restart" 2>/dev/null; then  # the job script looks for the flag; without one it would end the job
      armed=0 over=0; log "above the line twice: the trainer saves and starts again"; pkill -INT -u "$(id -u)" -f "^${MW_PYTHON:-/vol/bitbucket/fr1226/gloria/.venv/bin/python} -u -m porygon.v2.train .*--run-dir $L/run" || log "no trainer found"
    else log "above the line, but the flag cannot be written"; fi
  fi
  sleep "${MW_EVERY:-300}" 9>&-
done
