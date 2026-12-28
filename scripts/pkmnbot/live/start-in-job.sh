# start-in-job.sh JOB : on the login node (setsid nohup), the bot (start.sh) as a step of an allocation that is running, with four cores of its own. Never two at once: look first that the last one is gone.
# HANDOVER and bot.log are on the home disk: on a full shared disk the login check would count as failed because its output could not be written.
ulimit -Su hard; D=$HOME/porygon-runs/bot; H=$D/live; mkdir -p $H; J=$1; M=$(cat $D/MEM 2>/dev/null)
echo "$(date -u +%FT%TZ) start-in-job: the bot starts in $J" >> $H/HANDOVER
exec srun --jobid=$J --overlap -N1 -n1 -c4 --mem=${M:-12G} --gres=gpu:1 --job-name=bot bash -c "ulimit -Su hard; bash $D/start.sh --check >> $H/HANDOVER 2>&1 || { echo \"\$(date -u +%FT%TZ) start-in-job: the login check failed\" >> $H/HANDOVER; exit 1; }; echo \"\$(date -u +%FT%TZ) start: the bot starts on \$(hostname)\" >> $H/HANDOVER; exec bash $D/start.sh >> $H/bot.log 2>&1" </dev/null
