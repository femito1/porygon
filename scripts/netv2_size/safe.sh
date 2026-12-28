#!/usr/bin/env bash
# safe.sh small | big : beside train.sh, on the arm's machine. What the trainer has written only into this machine's memory because the shared disk is full (checkpoints, snapshots of opponents) gets a second copy on the
# home disk every five minutes: the newest checkpoint, and of the four newest snapshots those that the shared disk does not have. What has reached the shared disk leaves the home disk again. Reads the training's files, never changes them.
# (Codex's review of 2026-12-28: up to three hours of training existed only in memory.) To go on from these copies after the machine is lost: put them into ws-size-run-JOB-ARM/full/{run/checkpoints} and full/pool first.
set -u; ulimit -Su hard 2>/dev/null; ARM=$1; J=${SLURM_JOB_ID:?}
D=${SIZE_DIR:-/vol/bitbucket/fr1226/porygon-ws-netv2/council/size-20261224}/$ARM N=${SIZE_NEAR:-/tmp} K=${SIZE_SAFE:-$HOME/porygon-runs/size-safe}/$ARM; mkdir -p "$K"
exec 9> "$K/.lock"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $*" >> "$K/log"; }
whole() { [ -f "$2" ] && cmp -s "$1" "$2"; }
copy() { whole "$1" "$2" && return 0; mkdir -p "$(dirname "$2")"; cp -p "$1" "$2.tmp" 2>/dev/null && cmp -s "$1" "$2.tmp" && mv "$2.tmp" "$2" && say "kept ${2#"$K"/}" || { rm -f "$2.tmp"; say "NOT kept ${2#"$K"/}"; return 1; }; }
while [ -d "$N/ws-size-run-$J-$ARM" ]; do
  for h in "$N/ws-size-run-$J-$ARM"/*/; do s=$(basename "$h"); [ ! -e "$D/$s/final.pt" ] || continue
    new=$(ls "$h"run/checkpoints/ckpt_*.pt 2>/dev/null | tail -n 1)  # names hold the steps with leading zeros
    if [ -n "$new" ]; then n=$(basename "$new")
      if whole "$new" "$D/$s/run/checkpoints/$n" || copy "$new" "$K/$s/run/checkpoints/$n"; then for o in "$K/$s"/run/checkpoints/ckpt_*.pt; do [ ! -f "$o" ] || [ "$(basename "$o")" = "$n" ] || rm -f "$o"; done; fi
      [ ! -f "$h"stdout.log ] || cp -p "$h"stdout.log "$K/$s/" 2>/dev/null
    fi
    last=$(ls "$N/ws-size-$J-$ARM"/[0-9]*.pt 2>/dev/null | tail -n "${SAFE_SNAPS:-4}")  # not more: the home disk is small
    for p in $last; do n=$(basename "$p"); [ -f "$D/$s/pool/$n" ] || copy "$p" "$K/$s/pool/$n"; done
    for o in "$K/$s"/pool/[0-9]*.pt; do [ ! -f "$o" ] || { grep -q "/$(basename "$o")$" <<< "$last" && ! whole "$o" "$D/$s/pool/$(basename "$o")"; } || rm -f "$o"; done
  done
  for s in "$K"/*/; do [ ! -e "$D/$(basename "$s")/final.pt" ] || [ "$(find "$s" -name '*.pt' | wc -l)" = 0 ] || { find "$s" -name '*.pt' -delete; say "$(basename "$s") is finished on the shared disk"; }; done
  [ -z "${SAFE_ONCE:-}" ] || break
  sleep "${SAFE_EVERY:-300}" 9>&-
done
