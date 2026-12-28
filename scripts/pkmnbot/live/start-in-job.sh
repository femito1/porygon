# (four cores: with one it shares it with whatever else runs in the job)
# start-in-job.sh JOB : on the login node (setsid nohup), the bot (start-best.sh) as a step of an allocation that is running. Never two at once: look first that the last one is gone.
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; J=$1; M=$(cat $HOME/porygon-runs/bot/MEM 2>/dev/null)
echo "$(date -u +%FT%TZ) start-in-job: the bot starts in $J" >> $B/live/HANDOVER
exec srun --jobid=$J --overlap -N1 -n1 -c4 --mem=${M:-12G} --gres=gpu:1 --job-name=bot bash -c "ulimit -Su hard; bash $B/start-best.sh --check >> $B/live/HANDOVER 2>&1 || { echo \"\$(date -u +%FT%TZ) start-in-job: the login check failed\" >> $B/live/HANDOVER; exit 1; }; echo \"\$(date -u +%FT%TZ) start: the bot starts on \$(hostname)\" >> $B/live/HANDOVER; exec bash $B/start-best.sh >> $B/live/bot.log 2>&1" </dev/null
