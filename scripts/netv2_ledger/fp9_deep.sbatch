#!/bin/bash
# Porygon council 2026-12-15: COPY of wsp fpcal/code/fp9_iters.sbatch for the honest one-turn search player. Changes: our client is
# scripts/vs_foulplay.py --player honest from HC (a code copy holding scripts/netv2_ledger), its own port block (+8), results under
# OUTROOT, and the iteration guard matches that client. Everything about Foul Play and the server is unchanged.
# wsp fpcal (11-17): COPY of data's scripts/netv2_foulplay_fp9.sbatch (md5 7476be8b, the conf800 harness) with ONE
# change: Foul Play's MCTS runs a FIXED iteration count, --fp-iters N per 1000 ms of nominal budget (2 states x N,
# 4 x N/2 early), through scripts/wsp/fpcal/fp_fixed_iters.py, instead of --search-time-ms 1000 wall clock.
# Bookkeeping only besides that: OUT = $WSP/fpcal/runs/foulplay-net-<date>-<job>-<N> (not netv2's runs/), cpu.txt
# (lscpu), and a background check (fp_iters_check.py) that every "Iterations i: V" line of Foul Play's logs is N or
# N/2 (rounded up to 1000), or 1000 on a single-option state (11-17 fix, see fp_iters_check.py): a mismatch writes
# OUT/ITERS_MISMATCH and stops the games (the arm is then void). Run with cwd = the netv2
# cluster dir (src/, scripts/, .showdown-eval/ read only), like conf800 runs the fp9 harness:
#   cd $C && bash $WSP/fpcal/code/fp9_iters.sbatch NET N --gen 9 --seed S --fp-iters ITERS [vs_foulplay args]
#SBATCH --job-name=ws-netv2-foulplay
#SBATCH --partition=long
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
ROOT=$SLURM_SUBMIT_DIR; cd "$ROOT"
source scripts/netv2_common.sh
ALL="$*"
NET=$1; N=$2; shift 2
GEN=4; K=$(( $NPROC - 4 < 20 ? $NPROC - 4 : 20 )); FP_PAR=1; SEED=$SLURM_JOB_ID; FP_ITERS=
while [ $# -gt 0 ]; do
  case "$1" in
    --gen) GEN=$2; shift 2 ;; --k) K=$2; shift 2 ;; --fp-parallelism) FP_PAR=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;; --fp-iters) FP_ITERS=$2; shift 2 ;; *) break ;;
  esac
done
netv2_gen "$GEN"
[[ "$FP_ITERS" =~ ^[0-9]+000$ ]] || { echo "--fp-iters N required (a multiple of 1000, got '$FP_ITERS')" >&2; exit 2; }
WRAP=/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/code/fp_fixed_iters.py
[ -f "$WRAP" ] || { echo "no $WRAP" >&2; exit 1; }
# wsp: results under the wsp cluster dir, one dir per arm
netv2_out() { OUT=$OUTROOT/$1-$(date +%Y%m%d-%H%M%S)-$SLURM_JOB_ID-$FP_ITERS; mkdir -p "$OUT"; }
FP=${FP_DIR:-/vol/bitbucket/fr1226/foul-play}
FP_VENV=.venv; if [ "$GEN" = 9 ]; then FP_VENV=.venv-gen9; fi
# data-stream fix: gen9 Foul Play imports poke_engine from gloria's .engine-gen9 (its .venv-gen9 has none), exactly
# as gloria's scripts/slurm_foulplay.sbatch launches it (the 2026-11-07 gen9 baselines: PYTHONPATH=.engine-gen9:src).
FP_PYTHONPATH=; if [ "$GEN" = 9 ]; then FP_PYTHONPATH=$GLORIA/.engine-gen9:$GLORIA/src; fi
[ -x "$FP/$FP_VENV/bin/python" ] || { echo "no Foul Play venv $FP/$FP_VENV (run slurm_foulplay.sbatch once)" >&2; exit 1; }
grep -q "patched for the Porygon benchmark" "$FP/fp/websocket_client.py" ||
  { echo "Foul Play's local login is not patched (slurm_foulplay.sbatch does it)" >&2; exit 1; }
PER=$(( (N + K - 1) / K ))
netv2_out foulplay-net
netv2_manifest foulplay-net "$ALL (K=$K x $PER games, fp-parallelism $FP_PAR, Foul Play $(git -C "$FP" rev-parse --short HEAD 2>/dev/null || true), FIXED $FP_ITERS iterations per 1000 ms via $(md5sum < "$WRAP" | cut -c1-8))" "$NET"
lscpu > "$OUT/cpu.txt" 2>&1 || true
LOGS=${TMPDIR:-/tmp}/ws-netv2-fp-$SLURM_JOB_ID; mkdir -p "$LOGS"  # Foul Play logs are chatty: off the shared disk
PORT=$(( $(netv2_base_port) + 8 ))
LOOPS=()
# by our own names: a port can belong to another job (the job number modulo 800)
stop_clients() { pkill -u "$USER" -f "vs_foulplay.py .*--name-prefix hon${SLURM_JOB_ID}c" || true; }
stop_server() {  # ours only, by the job number in its environment
  local p
  for p in $(pgrep -u "$USER" -f "^node pokemon-showdown start --skip-build --no-security $PORT\$"); do
    if grep -qz "^SLURM_JOB_ID=$SLURM_JOB_ID\$" "/proc/$p/environ" 2>/dev/null; then kill "$p" 2>/dev/null || true; fi
  done
}
stop_foes() {  # the watch and Foul Play with its restart loops; their logs do not change after this
  local t
  kill "${LOOPS[@]}" 2>/dev/null || true; wait "${LOOPS[@]}" 2>/dev/null || true
  for ((t = 0; t < 60; t++)); do pkill -u "$USER" -f "run.py --websocket-uri .* --ps-username fp${SLURM_JOB_ID}x" || return 0; sleep 1; done
  echo "Foul Play does not stop" >&2; return 1
}
reap() {  # search workers that outlive their killed parent: they would write into the log of the next start
  while pkill -KILL -u "$USER" -f "run.py --websocket-uri .* --ps-username fp${SLURM_JOB_ID}x$1 "; do sleep 0.2; done
}
room() {  # Python drops log lines without a word when the disk is full, and the check would not see them missing
  [ "$(df --output=avail -k "$LOGS" | tail -1)" -ge "${LOG_ROOM_KB:-1000000}" ] || { echo "$(date -u +%FT%T) under 1 GB left for Foul Play's logs" > "$OUT/ITERS_MISMATCH"; return 1; }
}
trap 'stop_foes || true; stop_server; stop_clients
      rm -f "$OUT/teams"; for f in "$LOGS"/fp*.log; do gzip -c "$f" > "$OUT/$(basename "$f").gz" || true; done; rm -rf "$LOGS"' EXIT
for ((t = 0; ; t++)); do  # the server of the arm before may still be closing
  timeout 5 bash -c "exec 3<> /dev/tcp/localhost/$PORT" 2>/dev/null || break
  [ "$t" -lt 300 ] || { echo "port $PORT is still in use" >&2; exit 1; }; sleep 1
done
mkdir -p "$LOGS/teams"; ln -s "$LOGS/teams" "$OUT/teams"  # the server writes a file there for every battle it creates, our client reads none of them
NETV2_TEAMS=1 netv2_server "$PORT" "$OUT" "$SEED" '^fp'
created() { ls "$LOGS/teams" | wc -l; }
finished() { (cat "$OUT"/battles.jsonl 2>/dev/null || true) | wc -l; }
going() { comm -23 <(ls "$LOGS/teams" | sed 's/\.json$//' | sort) <( (cat "$OUT"/battles.jsonl 2>/dev/null || true) | grep -o '^{"roomid":"[^"]*' | cut -d'"' -f4 | sort) | wc -l; }  # battles created and not finished, by room
stop() { echo "$*" >&2; exit 1; }
void() { [ -e "$OUT/ITERS_MISMATCH" ] || [ -e "$OUT/STALLED" ]; }
netv2_preread "$FP/$FP_VENV" "$FP/fp" "$GLORIA"/.venv/lib/python3.12/site-packages/torch
netv2_wait_servers
NAMES=()
for ((i = 0; i < K; i++)); do
  NAMES+=("fp${SLURM_JOB_ID}x$i")
  # restarted if it exits (e.g. "timed out during handshake" while the server is still slow to start)
  (cd "$FP" && while true; do PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$FP_PYTHONPATH" "$FP_VENV"/bin/python "$WRAP" --iters-per-s "$FP_ITERS" run.py \
     --websocket-uri "ws://localhost:$PORT/showdown/websocket" --ps-username "fp${SLURM_JOB_ID}x$i" \
     --bot-mode accept_challenge --pokemon-format "$FORMAT" --search-time-ms 1000 --search-parallelism "$FP_PAR" \
     --run-count 1000000 --log-level INFO || echo "ended with $?"; reap "$i"; echo "restarting"; sleep 10; done) < /dev/null >> "$LOGS/fp$i.log" 2>&1 &
  LOOPS+=($!)
done
for ((i = 0; i < K; i++)); do  # importing on a slow shared disk can take minutes
  for ((t = 0; t < 1800; t++)); do grep -qs "Waiting for a" "$LOGS/fp$i.log" && continue 2; sleep 1; done
  echo "Foul Play instance $i did not start:" >&2; tail -20 "$LOGS/fp$i.log" >&2; exit 1
done
echo "$K Foul Play instances up on port $PORT"
# wsp: every logged per-state iteration count must be FP_ITERS (1000 ms states) or FP_ITERS/2 rounded up to 1000
# (500 ms states), or 1000 on a single-option state (poke-engine's own quick exit; fp_iters_check.py); checked every
# 60 s and once more after the games; a mismatch voids the arm and stops the games
CHECK=$HC/scripts/wsp/fpcal/fp_iters_check.py
[ -f "$CHECK" ] || { echo "no $CHECK" >&2; exit 1; }
iters_check() {  # iters_check [--final]: 0 all right, 1 a mismatch, 2 all right but not written down
  local msg new=$OUT/ITERS_OK.$BASHPID
  room || return 1
  if msg=$("$PY" -I "$CHECK" "$@" "$FP_ITERS" "$LOGS"/fp*.log 2>&1); then { echo "$(date -u +%FT%T) $msg" > "$new" && mv "$new" "$OUT/ITERS_OK"; } || return 2; return 0; fi
  echo "$(date -u +%FT%T) $msg" > "$OUT/ITERS_MISMATCH"; return 1
}
( DONE=0 SINCE=$SECONDS
  while sleep 60; do
    [ "$(finished)" = "$DONE" ] || { DONE=$(finished) SINCE=$SECONDS; }
    # our client gives a battle 30 minutes, and at most about as long to an opponent that is away: somebody hangs (a client that never logs in waits for ever)
    [ $((SECONDS - SINCE)) -lt 5400 ] || { stop_clients; echo "$DONE games, none in the last 90 minutes" > "$OUT/STALLED" || true; }
    iters_check || [ $? = 2 ] || stop_clients
  done ) &
LOOPS+=($!)
export PYTHONPATH="$HC:$HC/src:$GLORIA/.engine-gen9" PORYGON_NODE="$GLORIA/.node/bin/node" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
# several client processes: one Python process can only use one core for its searches. Each plays its own opponents; the server pairs battles by their order.
# Foul Play instances sometimes stop answering, and a client then gives them up: further rounds play the games that are missing.
CLIENTS=${CLIENTS:-4}
for ROUND in 0 1 2 3 4 5 6 7; do
  # the server numbers battles as they are created, so only games that were never created can be made up: wait for the battles still going on (their timer ends them)
  for ((t = 0; t < 180; t++)); do [ "$(going)" -gt 0 ] || break; sleep 10; done
  [ "$(going)" = 0 ] || stop "a battle was created and never finished: this arm cannot be completed"
  ! void || stop "$(cat "$OUT"/ITERS_MISMATCH "$OUT"/STALLED 2>/dev/null)"
  LEFT=$((N - $(created))); [ "$LEFT" -gt 0 ] || break
  [ "$ROUND" = 0 ] || echo "round $ROUND: $LEFT games are missing"
  # exactly the missing games: a full share for everybody, or one each for as many opponents as games are left (another set every round)
  EACH=$((LEFT / K)); ASK=$K; [ "$EACH" -gt 0 ] || { EACH=1; ASK=$LEFT; }
  PIDS=()
  for ((c = 0; c < CLIENTS; c++)); do
    MINE=(); for ((i = c; i < ASK; i += CLIENTS)); do MINE+=("${NAMES[$(((i + 5 * ROUND) % K))]}"); done
    [ ${#MINE[@]} -gt 0 ] || continue
    "$PY" "$HC/scripts/vs_foulplay.py" "$NET" --player honest --port "$PORT" --opponents "${MINE[@]}" --n $EACH --name-prefix "hon${SLURM_JOB_ID}c$c" --honest-seed $((c + 10 * ROUND)) \
      --results "$OUT/results-$ROUND-$c.jsonl" --format "$FORMAT" --no-totals "$@" > "$OUT/vs-$ROUND-$c.log" 2>&1 &
    PIDS+=($!)
  done
  wait "${PIDS[@]}" || true
done
# the last word: nothing writes to the logs any more, what the watch wrote does not count, and a check that fails or cannot be written down stops the arm
stop_foes || stop "Foul Play still runs"
rm -f "$OUT/ITERS_OK"; iters_check --final || stop "iteration check: $(cat "$OUT/ITERS_MISMATCH" 2>/dev/null || echo "not written down")"
! void || stop "$(cat "$OUT"/ITERS_MISMATCH "$OUT"/STALLED 2>/dev/null)"
[ "$(created)" = "$N" ] && [ "$(going)" = 0 ] || stop "$(created) battles created, $(going) of them not finished, $N registered"
# every game is there, in the server's record and in ours. No result is printed or computed here: fp_replay.py (or netv2_pool_ci.py OUT) does that, once everything is played
"$PY" -I "$HC/scripts/netv2_ledger/fp_audit.py" --complete "$OUT" "$N"
