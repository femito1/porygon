# FOR EMERGENCIES ONLY (it lost the training 40 minutes on 2026-12-28; a new job is better when a card is free).
# run-in-job.sh JOB : on the login node (setsid nohup). The main training's job script as a step of its own allocation, when the batch script itself cannot go on (2026-12-28: held up by a log that the full shared disk refused).
# run-in-job.sh JOB END : the step itself.
ulimit -Su hard; J=$1; W=/vol/bitbucket/fr1226/porygon-ws-netv2
if [ -n "${2:-}" ]; then
  pkill -u "$(id -u)" -f "^node pokemon-showdown start --skip-build --no-security $((20000 + J % 2000 * 16))\$"; sleep 2  # this job's own server only
  export SLURM_SUBMIT_DIR=$W SLURM_JOB_NAME=ws-netv2-r1 SLURM_JOB_PARTITION=a30 SLURM_MEM_PER_NODE=98304 SLURM_CPUS_ON_NODE=30 SLURM_JOB_END_TIME=$2
  rm -f "/tmp/ws-netv2-$J"/.toucher-*  # else the heartbeat that keeps train.log fresh is not started again, and the paused batch script requeues the job after 45 minutes (that happened on 2026-12-28 at 15:59Z)
  exec bash "$HOME/porygon-runs/bin/slurm_train_v2.sbatch" r1
fi
e=$(date -d "$(scontrol show job "$J" | grep -oE 'EndTime=[^ ]+' | cut -d= -f2)" +%s); [ -n "$e" ] || exit 1
cd $W && exec srun --jobid="$J" --overlap -N1 -n1 -c30 --mem=0 --gres=gpu:1 -J train bash "$HOME/porygon-runs/bin/run-in-job.sh" "$J" "$e" </dev/null
