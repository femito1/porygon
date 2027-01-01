#!/usr/bin/env bash
# poolmove.sh : login node (setsid nohup). The main training's new opponents are kept a second time on the home disk, because the shared one is full nearly always; the home disk is small. For every such copy: if the shared disk has the
# same bytes, the copy becomes a link to them; otherwise it is brought there whenever the disk takes 12 MB (folder runs/r1/pool-home), read back, and then linked. Nothing is removed that is not there twice, and the running training is not touched.
set -uo pipefail; ulimit -Su hard 2>/dev/null; H=${PM_HOME:-/homes/fr1226/porygon-runs/sighted/pool} R=${PM_RUNS:-/vol/bitbucket/fr1226/porygon-ws-netv2/runs/r1} W=${PM_WAIT:-30}; P=$R/pool-home; LOG=${PM_LOG:-$H/../poolmove.log}
exec 9> "$H/../lock-poolmove"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
link() { ln -s "$1" "$2.link" && touch -h -r "$2" "$2.link" && mv -T "$2.link" "$2"; }  # link KEPT COPY : in one step, the name is never missing; with the copy's time (the next job asks for the four newest first)
twin() { local f; for f in "$P/$1" "$R"/*/G9q/pool/"$1"; do [ -f "$f" ] && [ ! -L "$f" ] && [ "$(stat -c %s "$f")" = "$(stat -c %s "$H/$1")" ] && cmp -s "$f" "$H/$1" && { echo "$f"; return; }; done; return 1; }
say "starts on $(hostname)"; was=-1
while :; do linked=0 moved=0 left=0
  for f in "$H"/[0-9]*.pt; do [ -f "$f" ] && [ ! -L "$f" ] && [ -n "$(find "$f" -mmin +2)" ] || continue; b=${f##*/}
    if t=$(twin "$b"); then link "$t" "$f" && linked=$((linked + 1)); continue; fi
    if [ -e "$P/$b" ]; then left=$((left + 1)); [ "$was" != -1 ] || say "$b: another file of this name lies in pool-home, both stay"; continue; fi
    mkdir -p "$P" 2>/dev/null; t=$P/.$b.$$; if cp -p "$f" "$t" 2>/dev/null && cmp -s "$f" "$t" && [ ! -e "$P/$b" ] && mv -n "$t" "$P/$b" && cmp -s "$f" "$P/$b"; then link "$P/$b" "$f" && moved=$((moved + 1)); else rm -f "$t"; left=$((left + 1)); sleep "${PM_TRY:-2}"; fi
  done
  [ "$linked$moved" = 00 ] && [ "$left" = "$was" ] || say "$linked linked to the shared disk's own, $moved brought there, $left only at home"; was=$left
  [ -z "${PM_ONCE:-}" ] || break; sleep "$W"; done
