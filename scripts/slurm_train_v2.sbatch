#!/bin/bash
# Model v2 self-play PPO (porygon.v2.train) on a Slurm GPU node of the Imperial DoC cluster.
#
#   cd /vol/bitbucket/fr1226/porygon-ws-netv2 && mkdir -p logs
#   sbatch scripts/slurm_train_v2.sbatch RUN_NAME [extra porygon.v2.train args]
#
# ROOT = the submit dir (this checkout); code from $ROOT/src (first on PYTHONPATH), Showdown from $ROOT/pokemon-showdown
# (already installed; scripts/start_servers.sh builds it), venv and Node from /vol/bitbucket/fr1226/gloria.
# Settings in $ROOT/netv2.env (sourced; never `sbatch --export`, which gets jobs held on this cluster):
#   FORMAT=gen9randombattle  TOTAL=300000000  (total env steps)
#   RESUME=<.pt>     start from this checkpoint when the run has none of its own
#   ANCHOR=<.pt|.zip> evaluated against every --eval-every steps (best_model.pt by that score)
#   POOL_SEED=<dir>  v2 snapshots hard-linked into the run's pool when it is empty
#   CHAIN=<n>        follow-up jobs once this one ends short of TOTAL (counter kept per run in runs/RUN_NAME/chain_left)
#   TRAIN_ARGS="..." extra porygon.v2.train args for every job of every run (positional args after RUN_NAME win)
#   PRE_CMD="..."    run once per run before the first training start (e.g. a supervised refit that picks the init);
#                    marker runs/RUN_NAME/pre_done; netv2.env is sourced again afterwards
#   MIN_CORES / N_SELFPLAY / N_POOL: smaller jobs (default: refuse < 24 CPUs; 2 self-play + 1 pool battle per CPU)
#   COLLECTOR=fastenv  rollouts from fastenv (in-process Showdown: $ROOT/fastenv + porygon.fastenv*) instead of
#                    servers + poke-env workers: one server (in-training evaluation only), FASTENV_WORKERS (default
#                    CPUs - 2) x FASTENV_BATTLES (48) battles; pool share N_POOL / (N_SELFPLAY + N_POOL) as before;
#                    add --no-overlap (strictly on-policy) or keep the overlap with --decoupled
# netv2.env may branch on $RUN_NAME for per-run settings (it is sourced under set -e: end it with a true command).
#
# Layout: runs/RUN_NAME/<date>-<job>/ (train.log, stdout.log, tb/, checkpoints/, final_model.pt, best_model.pt) and
# runs/RUN_NAME/pool/ (snapshots). Every job resumes from the newest checkpoint / final model under runs/RUN_NAME, so
# a requeue (node failure, watchdog) or a chained job continues the same run; several RUN_NAMEs never touch each other.
# The run and pool live on the node (tmpfs, counts toward --mem) and are mirrored to runs/RUN_NAME every 10 min and
# at the end (the shared disk can stall for minutes). No results are pushed anywhere.
#SBATCH --job-name=ws-netv2-train
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --output=/homes/%u/porygon-runs/logs/slurm-%j.out
#SBATCH --requeue
set -euo pipefail
ulimit -Su hard 2>/dev/null || true  # a job submitted from the login node inherits its limit of 100 processes, and the trainer alone needs more (2026-12-28: ten jobs in a row died of it)
ROOT=$SLURM_SUBMIT_DIR; cd "$ROOT"
# A full shared disk must not end the job (2026-12-28: a successor died at its first refused echo, with it the start that was planned for it). What the script and its programs say goes through log_pipe.py, which
# keeps it in memory until the disk takes it. The output file is on the home disk: a job whose output file cannot be created is dead in a second (0:53, the same day). The run's folder there is made as soon as it can be.
LOGS=/homes/$USER/porygon-runs/logs; [ -d "$LOGS" ] || LOGS=$ROOT/logs
LOG_PIPE=${LOG_PIPE:-/homes/$USER/porygon-runs/bin/log_pipe.py}
if [ -f "$LOG_PIPE" ]; then
  exec > >("${PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}" "$LOG_PIPE" "$LOGS/slurm-$SLURM_JOB_ID.out" || cat > /dev/null) 2>&1
fi
RUN_NAME=${1:?usage: sbatch scripts/slurm_train_v2.sbatch RUN_NAME [porygon.v2.train args]}; shift
case $RUN_NAME in */*|.*|"") echo "bad RUN_NAME '$RUN_NAME'" >&2; exit 2;; esac
# The node-local run dir is known before netv2.env is first sourced, so a fresh job (requeue / successor) runs the
# lineage logic there at its first launch (it used to see no LOCAL: no lineage dirs, a stale resume file, empty pool).
LOCAL=${TMPDIR:-/tmp}/ws-netv2-$SLURM_JOB_ID; mkdir -p "$LOCAL/run" "$LOCAL/pool"
export LOCAL_RESTART=1  # this script also looks for the restart flag in $LOCAL, where a full shared disk cannot refuse it
[ -f netv2.env ] && source netv2.env
PY=${PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}
# a resubmission asks for this job's own resources (a bare sbatch got the #SBATCH defaults: a30, 30 CPUs, 96G)
RESUB=(--job-name="$SLURM_JOB_NAME" --partition="$SLURM_JOB_PARTITION" --gres=gpu:1 --cpus-per-task="${SLURM_CPUS_ON_NODE:-30}"
       --mem="${SLURM_MEM_PER_NODE:-98304}M" --time=72:00:00)
export PATH=${NODE_BIN:-/vol/bitbucket/fr1226/gloria/.node/bin}:$PATH
export PYTHONPATH=$ROOT/src${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
FORMAT=${FORMAT:-gen9randombattle}; TOTAL=${TOTAL:-300000000}
P=$(ulimit -Su); [ "$P" = unlimited ] || [ "$P" -ge 2000 ] || { echo "only $P processes allowed on $(hostname -s): the trainer needs more, not starting" >&2; exit 3; }
if ! "$PY" -c "import torch; assert torch.cuda.is_available(); print('cuda ok', torch.cuda.get_device_name())"; then
  # a node with a broken GPU (seen: CUDA unknown error): the same run goes on elsewhere. The successor that netv2.env has queued already keeps away from this node; only without one is a job submitted (never two)
  EXCL=$(hostname -s)${SLURM_JOB_EXC_NODES:+,$SLURM_JOB_EXC_NODES}
  NEXT=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING -o %i 2>/dev/null | head -n 1 || true)
  if [ -n "$NEXT" ]; then
    echo "no usable CUDA on $(hostname -s): $NEXT goes on, not on $EXCL" >&2
    scontrol update jobid="$NEXT" ExcNodeList="$EXCL" || true
  else
    echo "no usable CUDA on $(hostname -s): resubmitting $RUN_NAME excluding $EXCL" >&2
    sbatch "${RESUB[@]}" --exclude="$EXCL" scripts/slurm_train_v2.sbatch "$RUN_NAME" "$@"
  fi
  exit 1
fi
# code that does not load is no broken GPU: another node would not help
"$PY" -c "import torch, porygon.v2.train; print('code', porygon.v2.train.__file__)" || { echo "the training code does not load: not starting" >&2; exit 1; }
[ -f pokemon-showdown/package.json ] || { echo "no Showdown checkout at $ROOT/pokemon-showdown" >&2; exit 1; }

# A stand-in job (e.g. the run parked on another partition) never runs alongside the real one: YIELD_TO (netv2.env)
# names the job it gives way to; if one of ours by that name is already running, do nothing.
for name in ${YIELD_TO:-}; do
  if [ -n "$(squeue -h -u "$USER" -n "$name" -t RUNNING -o %i 2>/dev/null || true)" ]; then
    echo "$name is running: stand-in $SLURM_JOB_ID ($SLURM_JOB_NAME) exits without training"; exit 0
  fi
done

# Take over from a stand-in job of the same run (e.g. the run parked on the long partition while this job waited for
# its GPU): PREEMPT_NAMES (netv2.env) lists job names; any of ours still running gets SIGTERM (the trainer saves
# final_model.pt, the job mirrors and exits) and we wait until it has left the queue, so the two never write the
# same run at once; then the usual newest-checkpoint resume below picks up where it stopped.
for name in ${PREEMPT_NAMES:-}; do
  [ "$name" = "$SLURM_JOB_NAME" ] && continue
  for j in $(squeue -h -u "$USER" -n "$name" -t RUNNING -o %i 2>/dev/null || true); do
    echo "$(date -u +%T) stopping stand-in job $j ($name) before resuming $RUN_NAME"
    scancel --signal=TERM --batch "$j" || true
    for ((t = 0; t < 60; t++)); do
      [ -z "$(squeue -h -j "$j" -o %i 2>/dev/null || true)" ] && break
      sleep 30
    done
    [ -n "$(squeue -h -j "$j" -o %i 2>/dev/null || true)" ] && { echo "stand-in $j still running after 30 min: cancelling" >&2; scancel "$j" || true; sleep 60; }
  done
done

# The shared disk can make imports crawl (page faults on big shared libraries: 18 min stuck in NFS reads once, on
# triton / nvidia libs). One sequential read per library is fast and fills the page cache: do it up front.
SITE=$(dirname "$("$PY" -c 'import torch, os; print(os.path.dirname(torch.__file__))')")
( cd "$SITE" && timeout 900 find torch triton nvidia -name '*.so*' -size +1M -exec cat {} + > /dev/null ) || true
echo "$(date -u +%T) pre-read the large shared libraries"

# --- servers: one per ~3 cores, ports from the job id (nodes are shared) ---
# CPUs we really have: the cgroup's (OMP_NUM_THREADS unset — GNU nproc honours it, and we export 1 above, which once
# made every job size itself for 1 core), cross-checked with Slurm's count; the submit plugin may reshape -c.
CORES=$(env -u OMP_NUM_THREADS nproc)
[ -n "${SLURM_CPUS_ON_NODE:-}" ] && [ "$SLURM_CPUS_ON_NODE" -lt "$CORES" ] && CORES=$SLURM_CPUS_ON_NODE
echo "CPUs: nproc $(env -u OMP_NUM_THREADS nproc), SLURM_CPUS_ON_NODE ${SLURM_CPUS_ON_NODE:-?} -> using $CORES"
MIN_CORES=${MIN_CORES:-24}
if [ "$CORES" -lt "$MIN_CORES" ]; then
  echo "ERROR: only $CORES CPUs on $(hostname -s) ($SLURM_JOB_PARTITION), need >= $MIN_CORES: not starting" >&2; exit 3
fi
# once per run: PRE_CMD (netv2.env), e.g. G9's value-head refit that writes the RL init; then re-read netv2.env
if [ -n "${PRE_CMD:-}" ] && [ ! -f "$ROOT/runs/$RUN_NAME/pre_done" ]; then
  mkdir -p "$ROOT/runs/$RUN_NAME"
  echo "$(date -u +%T) PRE_CMD: $PRE_CMD"
  if (export ROOT RUN_NAME PY; eval "$PRE_CMD"); then touch "$ROOT/runs/$RUN_NAME/pre_done"; else echo "PRE_CMD failed (continuing)" >&2; fi
  [ -f netv2.env ] && source netv2.env
  echo "$(date -u +%T) PRE_CMD done; RESUME=${RESUME:-}"
fi
N_SERVERS=$(( CORES / 3 )); SELFPLAY=${N_SELFPLAY:-$(( CORES * 2 ))}; POOL_BATTLES=${N_POOL:-$CORES}  # netv2.env may cap them (memory)
COLLECT_ARGS=""
if [ "${COLLECTOR:-showdown}" = fastenv ]; then  # one server for the evaluator; fastenv workers on the other CPUs
  N_SERVERS=1
  COLLECT_ARGS="--collector fastenv --fastenv-workers ${FASTENV_WORKERS:-$(( CORES - 2 ))} --fastenv-battles ${FASTENV_BATTLES:-48}"
  export PORYGON_PS=${PORYGON_PS:-$ROOT/pokemon-showdown} PORYGON_NODE=${PORYGON_NODE:-$(command -v node)}
fi
BASE=$(( 20000 + (SLURM_JOB_ID % 2000) * 16 )); LAST=$(( BASE + N_SERVERS - 1 ))
# start_servers.sh writes the no-disk-writes training config only when there is none
CFG=pokemon-showdown/config/config.js
if [ -f "$CFG" ] && ! grep -q nofswriting "$CFG"; then rm -f "$CFG"; fi
stop_servers() { for ((p = BASE; p <= LAST; p++)); do pkill -u "$USER" -f "pokemon-showdown start --skip-build --no-security $p\$" || true; done; }
trap stop_servers EXIT
S=/homes/$USER/porygon-runs/bin/start_servers.sh; [ -f "$S" ] || S=scripts/start_servers.sh
SERVERS_ROOT=$ROOT SERVER_LOGS=$LOCAL/servers bash "$S" "$N_SERVERS" "$BASE"

# --- run directories ---
RUNS=$ROOT/runs/$RUN_NAME; mkdir -p "$RUNS/pool" || true
LATEST=$(ls -t "$RUNS"/*/checkpoints/*.pt "$RUNS"/*/final_model.pt 2>/dev/null | head -1 || true)
LATEST=${LATEST:-${RESUME:-}}
JOB_DIR=$RUNS/$(date +%Y%m%d-%H%M%S)-$SLURM_JOB_ID; mkdir -p "$JOB_DIR" || true
[ -f "$RUNS/chain_left" ] || echo "${CHAIN:-0}" > "$RUNS/chain_left" || true
if [ -n "${POOL_SEED:-}" ] && [ -z "$(ls -A "$RUNS/pool" 2>/dev/null || true)" ]; then
  cp -al "$POOL_SEED"/*.pt "$RUNS/pool"/ 2>/dev/null || cp -p "$POOL_SEED"/*.pt "$RUNS/pool"/ || true
fi
echo "run $RUN_NAME job $SLURM_JOB_ID on $(hostname): $FORMAT, resuming from ${LATEST:-scratch}, $SELFPLAY self-play + $POOL_BATTLES pool battles, ports $BASE-$LAST"

mkdir -p "$LOCAL/run" "$LOCAL/pool"  # LOCAL was set before netv2.env (top)
export TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor
# pool copied in the background, newest first (cp -p keeps the mtimes PoolOpponent's "recent" picks use); until
# snapshots arrive, pool battles fall back to the baseline bots (the pool directory is re-listed every battle)
( { ls -t "$RUNS"/pool/*.pt 2>/dev/null || true; } | while read -r f; do
    cp -p "$f" "$LOCAL/pool/.tmp" && mv "$LOCAL/pool/.tmp" "$LOCAL/pool/${f##*/}"; done ) &
prune() {  # the checkpoints of the run and of its lineage (run/G9q/...): all but the two newest leave this machine's memory, each only once its copy on the shared disk reads the same
  local d f; for d in "$LOCAL"/run/checkpoints "$LOCAL"/run/*/checkpoints; do [ -d "$d" ] || continue
    { ls -t "$d"/*.pt 2>/dev/null || true; } | tail -n +3 | while read -r f; do cmp -s "$f" "$JOB_DIR/${f#"$LOCAL"/run/}" && rm -f "$f" || true; done; done; return 0; }
# old opponents that the run's last folders already hold (same name, size and time) become links there instead of a new copy: each job used to put the whole history, 39 GB, on the shared disk once more (2026-12-28)
LINKS=(); while read -r d; do [ -z "$d" ] || [ "$d" -ef "$JOB_DIR" ] || LINKS+=(--link-dest="${d%/}"); done < <(ls -dt "$RUNS"/[0-9]*/ 2>/dev/null | head -n 6 || true)
mirror() {  # status = the rsyncs'
  mkdir -p "$JOB_DIR" "$RUNS/pool" && rsync -a ${LINKS[@]+"${LINKS[@]}"} --exclude '*.tmp' "$LOCAL/run/" "$JOB_DIR/" && rsync -a --exclude .tmp --exclude '*.tmp' "$LOCAL/pool/" "$RUNS/pool/" || return 1
}
# "|| true": when the shared disk is over quota, writing to this log fails too and set -e would end the loop (2026-12-14)
( while sleep 600; do mirror && prune || echo "$(date -u +%T) mirror FAILED" >&2 || true; done ) &
MIRROR=$!
# watchdog: if train.log is silent for 45 min (an eval takes ~10), requeue: the job restarts from its newest checkpoint
( while sleep 300; do
    # the newest of the job's log and the trainer's own (run/G9q/train.log): it must not depend on a helper that carries one over to the other (2026-12-28: the helper was dead, a healthy training was requeued)
    t=$(stat -c %Y "$LOCAL"/run/train.log "$LOCAL"/run/*/train.log 2>/dev/null | sort -n | tail -n 1 || true); [ -n "$t" ] || continue
    if [ $(( $(date +%s) - t )) -gt 2700 ]; then
      echo "$(date -u +%T) train.log silent for 45 min: requeueing" >&2
      mirror || true
      scontrol requeue "$SLURM_JOB_ID" || pkill -u "$USER" -f "porygon.v2.train --format $FORMAT --ports $BASE-"; break
    fi
  done ) &
WATCHDOG=$!
cleanup() {  # also on scancel / time limit (SIGTERM; Slurm allows ~30 s before SIGKILL)
  kill "$MIRROR" "$WATCHDOG" 2>/dev/null || true
  if mirror; then rm -rf "$LOCAL"; else echo "final mirror failed: keeping $LOCAL" >&2; fi
  stop_servers
}
trap cleanup EXIT

# Restart in place (new flags, same allocation): edit netv2.env, `touch runs/RUN_NAME/restart`, then
#   srun --jobid=J --overlap --ntasks=1 pkill -INT -f '^/vol/bitbucket/fr1226/gloria/.venv/bin/python -u -m porygon.v2.train'
# The trainer saves final_model.pt and exits; this loop re-reads netv2.env and relaunches it from that checkpoint.
STOPPED=0
trap 'STOPPED=1; kill -TERM "$TRAIN" 2>/dev/null || true' TERM  # the trainer saves final_model.pt and exits
while true; do
  # shellcheck disable=SC2086
  "$PY" -u -m porygon.v2.train --format "$FORMAT" --ports "$BASE-$LAST" --n-battles "$SELFPLAY" \
    --pool-battles "$POOL_BATTLES" --pool-dir "$LOCAL/pool" --run-dir "$LOCAL/run" \
    ${LATEST:+--resume "$LATEST"} ${ANCHOR:+--anchor "$ANCHOR"} --total-steps "$TOTAL" --max-hours 70.5 \
    $COLLECT_ARGS ${TRAIN_ARGS:-} "$@" >> "$LOCAL/run/stdout.log" 2>&1 &
  TRAIN=$!
  RC=0
  while kill -0 "$TRAIN" 2>/dev/null; do wait "$TRAIN" && RC=0 || RC=$?; done
  if [ "$STOPPED" = 0 ] && { [ -f "$RUNS/restart" ] || [ -f "$LOCAL/restart" ]; } && { [ -f "$LOCAL/run/final_model.pt" ] || ls "$LOCAL"/run/*/final_model.pt > /dev/null 2>&1; }; then
    rm -f "$RUNS/restart" "$LOCAL/restart" || true  # over quota, rm fails on closing the log after removing the flag
    [ -f netv2.env ] && source netv2.env
    LATEST=$LOCAL/run/final_model.pt
    [ -f "$LATEST" ] || LATEST=$(ls -t "$LOCAL"/run/*/final_model.pt 2>/dev/null | head -n 1 || true)
    echo "$(date -u +%T) restart in place from $LATEST with TRAIN_ARGS='${TRAIN_ARGS:-}'" | tee -a "$LOCAL/run/train.log" || true
    continue
  fi
  break
done
trap cleanup EXIT
kill "$MIRROR" 2>/dev/null || true; mirror || true
if [ "$RC" -ne 0 ] && [ "$RC" -ne 143 ] && [ "$RC" -ne 130 ]; then  # a crashed trainer must fail the job (not COMPLETED / exit 0)
  echo "ERROR: trainer exited with $RC; tail of stdout.log:" >&2; tail -25 "$LOCAL/run/stdout.log" >&2 || true; exit "$RC"
fi

# --- continue in a new job (72 h walltime) unless the chain is used up or training is done ---
STEPS=$({ grep -oE "steps [0-9,]+ \(" "$LOCAL/run/train.log" 2>/dev/null || true; } | tail -1 | tr -dc 0-9)
LEFT=$(cat "$RUNS/chain_left" 2>/dev/null || echo 0)
if [ "${LEFT:-0}" -gt 0 ] && { [ -f "$JOB_DIR/final_model.pt" ] || ls "$JOB_DIR"/*/final_model.pt > /dev/null 2>&1; } && [ "${STEPS:-0}" -lt "$TOTAL" ]; then
  echo $(( LEFT - 1 )) > "$RUNS/chain_left"
  sbatch "${RESUB[@]}" scripts/slurm_train_v2.sbatch "$RUN_NAME" "$@"
fi
