#!/usr/bin/env bash
# prune.sh LOCAL_RUN SHARED_RUN : beside a training whose job script still misses its lineage's folder (job 1604209; later jobs do it themselves). Every half hour all but the two newest checkpoints leave this machine's memory, each only
# (SHARED_RUN may be a pattern.) once its copy on the shared disk reads the same (allowed by the person on 2026-12-28).
set -u; ulimit -Su hard 2>/dev/null; L=$1 S=$2
while [ -d "$L" ]; do
  ls -t "$L"/*/checkpoints/ckpt_*.pt 2>/dev/null | tail -n +3 | while read -r f; do for c in $S/${f#"$L"/}; do [ ! -f "$c" ] || ! cmp -s "$f" "$c" || { rm -f "$f"; echo "$(date -u +%FT%TZ) gone $(basename "$f")"; break; }; done; done
  [ -z "${ONCE:-}" ] || break; sleep "${EVERY:-1800}"
done
