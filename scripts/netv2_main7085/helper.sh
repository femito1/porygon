#!/usr/bin/env bash
# helper.sh WORKERS STOP_AT : a spare card helps until STOP_AT (seconds since 1970) with a list of its own, from the middle (tasks-mid.txt), so that a stop file ends only its own workers (DECISION-7.md, second answer).
# The incumbent's rest and the challenger come first; SIXTURNS fills the time until the challenger is registered. At STOP_AT every worker ends the shard it is at. Nothing else is played, no score is computed.
set -uo pipefail; ulimit -Su hard; S=${F_HOME:-/homes/fr1226/porygon-runs}; M=$S/main7085; N=$1 END=$2; W=${F_WAIT:-60}
say() { echo "$(date -u +%FT%TZ) helper ($(hostname -s)): $*" | tee -a "$M/STATUS"; }
late() { [ "$(date +%s)" -ge "$END" ]; }
there() { [ -e "$M/$1/REGISTRATION.sha256" ]; }
full() { local x n=0; while read -r x _; do [ -e "$M/$1/done/$x.jsonl.gz" ] || return 1; n=$((n + 1)); done < "$M/$1/tasks-front.txt"; [ "$n" -gt 0 ]; }
help() {  # help FOLDER [OTHER] : until it is full, STOP_AT, or OTHER is registered
  local d=$M/$1 p k; there "$1" && ! full "$1" && ! late || return 0
  k=$(($(wc -l < "$d/tasks-front.txt") / 2)); [ -s "$d/tasks-mid.txt" ] || { { tail -n +$((k + 1)) "$d/tasks-front.txt"; head -n "$k" "$d/tasks-front.txt"; } > "$d/mid.tmp" && mv "$d/mid.tmp" "$d/tasks-mid.txt"; } || return 1
  [ "$(sort "$d/tasks-mid.txt" | sha256sum)" = "$(sort "$d/tasks-front.txt" | sha256sum)" ] || { say "STOPPED: the list of $1"; return 1; }
  (flock 8) 8>> "$d/lock-$(hostname -s)"; rm -f "$d/STOP-mid"; bash "$M/code/scripts/netv2_main7085/play.sh" "$d" mid "$N" 8>&- & p=$!
  while kill -0 "$p" 2>/dev/null; do
    if late || { [ -n "${2:-}" ] && there "$2" && ! full "$2"; }; then touch "$d/STOP-mid"; while pgrep -P "$p" -f deep_worker.sh > /dev/null; do sleep "$W"; done; kill "$p" 2>/dev/null; wait "$p"; rm -f "$d/STOP-mid"; return 0; fi
    sleep "$W"
  done; wait "$p" || { say "the player of $1 failed"; return 1; }; }
say "helps with $N workers until $(date -u -d "@$END" +%H:%M)Z"
until late; do help sight && help challenger && help six challenger || exit 1; ! late || break; sleep "$W"; done
say "ends"
