#!/usr/bin/env bash
# keep_newest.sh RUN_DIR DEST : on a training's machine. Every five minutes the training's newest state (a regular checkpoint, or final_model.pt after a clean end) is copied to DEST on the home disk, where only the newest one
# stays. For a line whose last state must survive a full shared disk (G9P4 on 2026-12-29: Codex's review of 12-28). Ends when RUN_DIR is gone.
set -u; ulimit -Su hard 2>/dev/null; R=$1 K=$2; mkdir -p "$K"; exec 9> "$K/.lock"; flock -n 9 || { echo "already runs"; exit 1; }
while [ -d "$R" ]; do
  n=$(ls -t "$R"/final_model.pt "$R"/checkpoints/*.pt 2>/dev/null | head -n 1)
  if [ -n "$n" ]; then m=$K/$(date -u -r "$n" +%Y%m%dT%H%M%S)-$(basename "$n")
    if [ ! -e "$m" ]; then
      if cp -p "$n" "$m.tmp" 2>/dev/null && cmp -s "$n" "$m.tmp" && mv "$m.tmp" "$m"; then echo "$(date -u +%FT%TZ) kept $(basename "$m")" >> "$K/log"; ls "$K"/*.pt | grep -vxF "$m" | xargs -r rm -f
      else rm -f "$m.tmp"; echo "$(date -u +%FT%TZ) NOT kept $(basename "$n")" >> "$K/log"; fi
    fi
  fi
  [ -z "${KEEP_ONCE:-}" ] || break; sleep "${KEEP_EVERY:-300}" 9>&-
done
