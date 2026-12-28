# move.sh OLD NEW AT : waiter on the login node (setsid nohup). At AT (UTC), or when the job OLD has ended, the bot finishes its battles in OLD and leaves; as soon as the job NEW runs it starts there. Never two at once: nothing starts
# unless the old one is seen gone. Everything it writes is on the home disk. It replaces the moves of 12-26/27, whose flags were on the shared disk and which went by way of a training machine (one battle at a time there).
ulimit -Su hard 2>/dev/null; D=${BOT_DIR:-$HOME/porygon-runs/bot}; OLD=${1:?} NEW=${2:?} at=$(date -u -d "${3:?}" +%s) || exit 1; P=${POLL:-60}; giveup=$((at + 172800))
say() { echo "$(date -u +%FT%TZ) move $OLD -> $NEW: $*" >> "$D/live/HANDOVER"; }
jobs_() { squeue -u "$USER" -h -o "%i %T" 2>/dev/null </dev/null; }  # an empty answer is a failed squeue, not an ended job
say "waiting on $(hostname) until $3"; n=0
until [ "$(date -u +%s)" -ge "$at" ] || [ $n -ge 3 ]; do sleep "$P"; o=$(jobs_) && [ -n "$o" ] && { grep -q "^$OLD RUNNING" <<< "$o" && n=0 || n=$((n + 1)); }; done
r=; for try in 1 2 3 4 5 6; do o=$(jobs_); [ -z "$o" ] || grep -q "^$OLD RUNNING" <<< "$o" || { r=gone; break; }
  r=$(srun --propagate=NONE --jobid="$OLD" --overlap -N1 -n1 -c1 --mem=100M --job-name=move bash -c 'ulimit -Su hard; A="^bash .*/code-best/scripts/pkmnbot/run.sh"; p=$(pgrep -u $(id -u) -f "$A"); [ -n "$p" ] || { echo gone; exit; }; kill -TERM $p
    for i in $(seq 240); do pgrep -u $(id -u) -f "$A|^[^ ]*python.* -m scripts.pkmnbot.(arena|lanes)" > /dev/null || { echo gone; exit; }; sleep 3; done; echo still' </dev/null 2>/dev/null); say "old bot: ${r:-no answer}"
  [ "$r" != gone ] || break; sleep "$((P / 2))"; done
[ "$r" = gone ] || { say "the old bot is not seen gone: nothing started, a person has to look"; exit 1; }
say "old bot gone, waiting for $NEW"
until o=$(jobs_) && grep -q "^$NEW RUNNING" <<< "$o"; do [ "$(date -u +%s)" -lt "$giveup" ] || { say "$NEW never ran; bot offline"; exit 1; }; sleep "$P"; done
sleep "$P"; say "$NEW runs: the bot starts there"; exec bash "$D/start-in-job.sh" "$NEW"
