# trial.sh : waiter on the login node (setsid nohup). As soon as a challenger is READY (netv2_harm/promote.sh; MAIN7085 before SIXTURNS before DEDUCE), TRIAL 4 goes online (TRIAL4-PREREG.md): the bot finishes its battles and leaves, start.sh finds the file
# TRIAL and plays both arms, in the same job. Never two bots at once: nothing starts unless the old one is seen gone. If no battle of the trial is recorded within half an hour, the file is taken away and the bot plays as before.
# A challenger with a program of its own (trial/code, DEDUCE) changes places with code-best while no bot runs: every script of the bot looks for it there, and start.sh checks it by repo.md5. Both arms play in it; after a failed start it goes back.
# Not within the last three hours of the bot's job: then move.sh has the word, and the trial begins in the next job. Everything it writes is on the home disk. ONLINE: name, challenger, arm, first battle.
ulimit -Su hard 2>/dev/null; D=${BOT_DIR:-$HOME/porygon-runs/bot} P=${PROMOTE_DIR:-$HOME/porygon-runs/promote} W=${POLL:-60} T=trial-4
exec 9> "$P/lock-trial"; flock -n 9 || { echo "already waits"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $T: $*" | tee -a "$P/STATUS" >> "$D/live/HANDOVER"; }
job() { squeue -s -u "$USER" -h -o "%i %j" 2>/dev/null </dev/null | awk '$2 == "bot" {sub(/\..*/, "", $1); print $1}' | head -n 1; }  # the job in which the bot runs
left() { squeue -j "$1" -h -o %L 2>/dev/null </dev/null | awk -F'[-:]' 'NF {d = NF > 3 ? $1 : 0; h = NF > 2 ? $(NF - 2) : 0; print 60 * (24 * d + h) + $(NF - 1)}'; }  # its minutes
leave() {  # leave JOB : the bot finishes its battles; 0 only if it is seen gone
  local r try; for try in 1 2 3 4 5 6; do
    r=$(srun --propagate=NONE --jobid="$1" --overlap -N1 -n1 -c1 --mem=100M --job-name=trial bash -c 'ulimit -Su hard; A="^bash .*/code-best/scripts/pkmnbot/run.sh"; p=$(pgrep -u $(id -u) -f "$A"); [ -n "$p" ] || { echo gone; exit; }; kill -TERM $p
      for i in $(seq 240); do pgrep -u $(id -u) -f "$A|^[^ ]*python.* -m scripts.pkmnbot.(arena|lanes)" > /dev/null || { echo gone; exit; }; sleep 3; done; echo still' </dev/null 2>/dev/null); say "old bot: ${r:-no answer}"
    [ "$r" != gone ] || return 0; sleep "$W"; done; return 1; }
start() { setsid nohup bash "$D/start-in-job.sh" "$1" 9>&- > /dev/null 2>&1 & }
put() {  # put in|back : the trial's own program, if it has one, and its list of files. back undoes what in has done, also half of it
  if [ "$1" = in ]; then [ -d "$from/code" ] || return 0
    cp "$D/repo.md5" "$D/repo.md5.before-$T" && mv "$D/code-best" "$D/code-before-$T" && mv "$from/code" "$D/code-best" && cp "$from/repo.md5" "$D/repo.md5.tmp" && mv "$D/repo.md5.tmp" "$D/repo.md5"
  else [ -d "$D/code-before-$T" ] || return 0
    { [ ! -d "$D/code-best" ] || mv "$D/code-best" "$from/code"; } && mv "$D/code-before-$T" "$D/code-best" && mv "$D/repo.md5.before-$T" "$D/repo.md5"; fi; }
[ ! -e "$P/ONLINE" ] || { echo "a trial is or was online"; exit 0; }
say "waits for a challenger on $(hostname)"
until r=$(cat "$P/MAIN7085/trial/READY" 2>/dev/null || cat "$P/SIXTURNS/trial/READY" 2>/dev/null || cat "$P/DEDUCE/trial/READY" 2>/dev/null); do sleep "$W"; done
read -r check arm sha <<< "$r"; from=$P/$check/trial new=-
if grep -q '"net"' "$from/arms.json"; then new=new-$check.pt; rm -f "$D/$new"; ln "$from/new.pt" "$D/$new" && [ "$(sha256sum < "$D/$new" | cut -c1-16)" = "$sha" ] || { say "FAILED: the network of $check"; exit 1; }; else sha=-; fi
if [ "$check" = DEDUCE ]; then  # never in the live bot's own program, which does not know the option; and only the very program in which the live arm was seen to play as before
  [ -d "$from/code" ] && [ -s "$from/PARITY" ] && [ "$(sha256sum < "$from/repo.md5" | cut -c1-64)" = "$(cat "$from/PARITY")" ] && (cd "$from/code" && md5sum --quiet -c ../repo.md5) || { say "FAILED: DEDUCE's program is missing or is not the one that was compared with the live one"; exit 1; }; fi
cp "$from/arms.json" "$D/$T-arms.json" || { say "FAILED: the arms"; exit 1; }
[ ! -e "$D/code-before-$T" ] || { say "FAILED: code-before-$T is there already, a person has to look"; exit 1; }
until J=$(job) && [ -n "$J" ] && m=$(left "$J") && [ "${m:-0}" -ge 180 ]; do sleep "$W"; done
say "$check is ready: live against $arm, in job $J"
leave "$J" || { say "FAILED: the old bot is not seen gone, nothing started, a person has to look"; exit 1; }
put in || { put back; say "FAILED: the trial's program could not be put in place, the bot plays as before"; start "$J"; exit 1; }
n=$(wc -l < "$D/live/bot.log"); echo "$T $(sha256sum < "$D/$T-arms.json" | cut -c1-16) $new $sha" > "$D/TRIAL.tmp" && mv "$D/TRIAL.tmp" "$D/TRIAL"; start "$J"
for i in $(seq 30); do sleep "$W"
  if grep -q "\"trial\": \"$T\"" "$D/live/results.jsonl"; then
    first=$(tail -n +$((n + 1)) "$D/live/bot.log" | grep -oE 'battle-gen9randombattle-[0-9]+ starts' | grep -oE '[0-9]{4,}' | sort -n | head -n 1)
    echo "$T $check $arm $first" > "$P/ONLINE"; say "ONLINE: live against $arm ($check), first battle $first"; exit 0; fi
done
say "FAILED: no battle of the trial within half an hour, the bot plays as before: $(tail -n 1 "$D/live/bot.log" | cut -c1-200)"; mv "$D/TRIAL" "$D/TRIAL.failed"; leave "$J" && put back && start "$J"; exit 1
