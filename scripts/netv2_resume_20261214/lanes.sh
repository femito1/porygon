# Wait for another lane of this directory. Returns when it reports an end, or when its Slurm step has vanished (a
# killed step leaves a stale status, which must not block the lanes behind it).
wait_lane() {
  local dir=$root/$1 gone=0 step steps
  until grep -qE '^(COMPLETE|FAILED|VOID)' "$dir/STATUS" 2>/dev/null; do
    step=$(cat "$dir/STEP" 2>/dev/null || true)
    if steps=$(squeue -h -s -j "${step%%.*}" -o %i 2>/dev/null) && [ -n "$steps" ]; then
      if grep -qxF "$step" <<< "$steps"; then gone=0; else gone=$((gone + 1)); fi
    fi
    if ((gone >= 5)); then echo "$(date -u +%FT%TZ) $1: step ${step:-none} is gone, status '$(cat "$dir/STATUS")'" | tee -a "$D/UPSTREAM"; return 0; fi
    sleep 60
  done
  echo "$(date -u +%FT%TZ) $1: $(cat "$dir/STATUS")" | tee -a "$D/UPSTREAM"
}
