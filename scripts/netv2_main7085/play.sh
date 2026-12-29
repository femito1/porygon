#!/usr/bin/env bash
# play.sh DIR LIST WORKERS : plays DIR/tasks-LIST.txt until every shard is there (PREREG.md). Several machines may play the same DIR, each with its own list (front, back). May be started again: finished shards stay.
# The state is on the home disk (the shared one is full). Claims of a machine that gave no sign of life for 20 minutes are free again, and so are this machine's own of an earlier round.
set -uo pipefail; ulimit -Su hard; R=$(realpath "$1") LIST=$2 N=$3; H=$(hostname -s)
exec 9> "$R/lock-$H"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) ${R##*/} $LIST ($H): $*" | tee -a "$R/STATUS"; }
(while kill -0 $$ 2>/dev/null; do touch "$R/beat-$H"; sleep 60; done) > /dev/null 2>&1 9>&- &
lives() { [ -n "$(find "$R" -maxdepth 1 -name "beat-$1" -mmin -20)" ]; }
have() { local n=0 x; while read -r x _; do [ ! -e "$R/done/$x.jsonl.gz" ] || n=$((n + 1)); done < "$R/tasks-$LIST.txt"; echo $n; }
free() { local c w; for c in "$R"/claims/*; do [ -d "$c" ] && [ ! -e "$R/done/${c##*/}.jsonl.gz" ] || continue
    w=$(cut -d' ' -f1 "$c/who" 2>/dev/null); w=${w%%.*}; [ "$w" = "$H" ] || { [ -n "$w" ] && ! lives "$w"; } || [ -n "$(find "$c" -maxdepth 0 -mmin +240)" ] || continue
    rm -r "${c:?}"; done; }
all=$(wc -l < "$R/tasks-$LIST.txt"); [ "$all" -gt 0 ] || { say "STOPPED: no list"; exit 1; }
last=-1 still=0; say "starts with $(have) of $all, $N workers"
while now=$(have); [ "$now" -lt "$all" ]; do
  free; bash "$R/code/scripts/netv2_ledger/deep_worker.sh" "$R" "$LIST" "$N" 0 9>&- & wait $!
  now=$(have); [ "$now" -lt "$all" ] || break
  if [ "$now" = "$last" ]; then still=$((still + 1)); else still=0 last=$now; fi
  [ $still -lt 60 ] || { say "STOPPED: nothing new in $still rounds, $now of $all"; exit 1; }
  sleep "${PLAY_AGAIN:-120}"
done
say "all $all"
