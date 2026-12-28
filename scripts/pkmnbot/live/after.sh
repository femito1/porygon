# after.sh : login node. The timing test's driver ends with the old start script, which writes to the shared disk. If no bot runs four minutes after its last line, it is started from here. Never two at once.
ulimit -Su hard; D=$HOME/porygon-runs/bot; J=1597565; say() { echo "$(date -u +%FT%TZ) after: $*" >> $D/STATUS; }
bots() { squeue -s -u $USER -h -o "%i %j" </dev/null 2>/dev/null | awk '$2 == "bot"' ; }
until grep -qE "QUALIFIED|STOPPED: the smoke" <(sed '1,/14:49:38Z/d' $D/STATUS); do sleep 20; done; sleep 240
for i in 1 2 3; do q=$(squeue -s -u $USER -h -o "%i %j" </dev/null 2>/dev/null); [ -n "$q" ] && break; sleep 20; done
[ -n "$q" ] || { say "squeue does not answer: nothing started"; exit 1; }
b=$(bots); if [ -n "$b" ]; then say "the bot runs: $b"; exit 0; fi
pkill -u $USER -f "start-in-job.s[h] $J"; sleep 5; say "no bot: started from the home disk"; exec bash $D/start-in-job.sh $J
