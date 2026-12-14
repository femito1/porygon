#!/bin/bash
# Network + search slot runner (test plan: .orchestra/fastenv/NETSEARCH-DESIGN.md §6). Every arm of a plan plays one
# opponent on fastenv's own copy of the duplicate-battle benchmark server ($C/.showdown-eval: smogon 7b02eb3 + the
# duplicate patch, code-identical to netv2's), through netv2's harness (porygon.v2.evaluate via netsearch_h2h.py, so
# `netsearch:` specs work), in blocks of BLOCK_PAIRS duplicate pairs with the arms rotated every round. Block j of
# every arm plays on a fresh server seeded "${TAG}b${j}": all arms see the same team pairs. After each block a look
# (netsearch_slot.py look): with FUTILITY set, an arm whose upper 95% bound falls below it stops; empty = fixed n.
#   bash scripts/fastenv/netsearch_slot.sh PLAN.env [OUT]     (inside a job: netsearch_slot.sbatch, or a helper step)
# The first call copies this tree's src + scripts and netv2's src/porygon into OUT/code and re-runs itself from that
# copy, so syncs during the run cannot change it. OUT default: $C/runs/netsearch-NAME-<date>-<job>.
# PLAN.env (bash, sourced): NAME GEN TAG OPP ARMS=(spec ...) BLOCK_PAIRS BLOCKS CONC FUTILITY MIN_CPUS
#   [NETV2_DIR (a frozen copy of netv2's tree to take src/porygon from; default its live cluster dir)]
#   [SEQ_DESIGN (a wsp seq_design.py JSON: after each block, vendor/seq_monitor.py on the arm's blocks in block order
#   (--order sequential --final); SUCCESS / FUTILITY stops the arm: arm-K/STOPPED + arm-K/SEQ_DECISION, looks in
#   arm-K/seq-look-J.txt)]
#   [BLOCK_TIMEOUT_MIN (default 240)] [DRY_P=(p ...): NS_DRY=1 writes synthetic games with these win rates instead
#   of playing (laptop dry runs of the control flow)].
# A block plays in a node-local directory (NS_LOCAL, default ${TMPDIR:-/tmp}/ws-fastenv-ns-<job>), copied to OUT at its
# end: appends to the shared disk can stall an event loop for seconds (wsp measured ≈ 2 s per game for the server's
# duplicate log), and the hybrid logs every searched decision. A failed publication preserves the node-local
# block and reports its recovery path. The normal audit sees only fully published blocks.
# OPP=foulplay[:ms=MS][,parallelism=P] (Stage 3b): the arms play Foul Play instead, CONC instances per block (one battle
# each, scripts/fastenv/foulplay_instances.sh; FP_DIR default /vol/bitbucket/fr1226/foul-play, its gen9 venv with
# PYTHONPATH=$G/.engine-gen9:$G/src as the gen9 Foul Play benchmark), through scripts/vs_foulplay.py --player spec (one
# player per instance on ONE engine pool). Defaults ms=1000, parallelism=1 (= the benchmark's Foul Play).
# OPP=foulplay:...,iters=N (LA2-2030's FP200, 11-23): Foul Play runs through wsp's fixed-iteration launcher
# (fp_fixed_iters.py: N MCTS iterations per 1000 ms of nominal budget instead of wall clock; NS_FP_WRAP, default wsp's
# fpcal/code copy) and wsp's iteration check (fp_iters_check.py next to it) runs on each block's Foul Play logs every
# 300 s and at the block's end: OK -> arm-K/block-J/ITERS_OK; a mismatch -> block-J/ITERS_MISMATCH + OUT/ITERS_MISMATCH,
# the block's client is stopped and the run ends with HARNESS_FAIL (void).
# Control: touch OUT/STOP = stop after the current block; OUT/STOP_NOW = kill the current block and stop.
# Output: OUT/manifest.txt, OUT/looks.jsonl, OUT/result.txt + result.json (netsearch_slot.py report), arm-K/block-J/.
set -uo pipefail
PLAN=$1
C=${NS_ROOT:-/vol/bitbucket/fr1226/porygon-ws-fastenv}
G=${NS_GLORIA:-/vol/bitbucket/fr1226/gloria}
NV_LIVE=${NS_NETV2:-/vol/bitbucket/fr1226/porygon-ws-netv2}
JOB=${SLURM_JOB_ID:-local$$}
DRY=${NS_DRY:-0}

if [ -z "${NS_SNAPSHOT:-}" ]; then
  source "$PLAN"
  NV_LIVE=${NETV2_DIR:-$NV_LIVE}  # a plan may name a frozen copy of netv2's tree (src/porygon + COMMIT)
  OUT=${2:-$C/runs/netsearch-$NAME-$(date -u +%Y%m%d-%H%M%S)-$JOB}
  [ ! -e "$OUT/manifest.txt" ] || { echo "$OUT already holds a run" >&2; exit 1; }
  mkdir -p "$OUT/code/netv2src" || exit 1
  SRC=$(cd "$(dirname "$0")/../.." && pwd)
  rsync -a --exclude __pycache__ "$SRC/src" "$SRC/scripts" "$OUT/code/" || exit 1
  [ ! -f "$SRC/COMMIT" ] || cp "$SRC/COMMIT" "$OUT/code/"
  if [ "$DRY" != 1 ]; then
    rsync -a --exclude __pycache__ "$NV_LIVE/src/porygon" "$OUT/code/netv2src/" || exit 1
    cp "$NV_LIVE/COMMIT" "$OUT/code/netv2src/COMMIT" 2>/dev/null || true
  fi
  cp "$PLAN" "$OUT/plan.env"
  printf '%s\n' "${ARMS[@]}" > "$OUT/arms.txt"
  NS_SNAPSHOT=1 exec bash "$OUT/code/scripts/fastenv/netsearch_slot.sh" "$OUT/plan.env" "$OUT"
fi

OUT=$2
CODE=$OUT/code
source "$OUT/plan.env"
FORMAT=gen${GEN}randombattle
BLOCK_TIMEOUT_MIN=${BLOCK_TIMEOUT_MIN:-240}
PS=$C/.showdown-eval
PY=${NS_PY:-$G/.venv/bin/python}
export PATH=$G/.node/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PORYGON_GEN=$GEN NETV2_SRC=$CODE/netv2src
export PYTHONPATH=$CODE/src
[ "$GEN" != 9 ] || export PYTHONPATH=$G/.engine-gen9:$CODE/src
SLOT="$PY $CODE/scripts/fastenv/netsearch_slot.py"
FP_MODE=0
case "$OPP" in
  foulplay|foulplay:*)
    FP_MODE=1
    FP_DIR=${NS_FOULPLAY:-/vol/bitbucket/fr1226/foul-play}
    FP_OPTS=${OPP#foulplay}; FP_OPTS=${FP_OPTS#:}
    FP_MS=1000 FP_PAR=1 FP_ITERS=
    for kv in ${FP_OPTS//,/ }; do
      case "$kv" in
        ms=*) FP_MS=${kv#ms=} ;; parallelism=*) FP_PAR=${kv#parallelism=} ;; iters=*) FP_ITERS=${kv#iters=} ;;
        *) echo "unknown foulplay option $kv" >&2; exit 1 ;;
      esac
    done
    if [ -n "$FP_ITERS" ]; then
      [[ "$FP_ITERS" =~ ^[0-9]+000$ ]] || { echo "foulplay iters=N: a multiple of 1000 (got '$FP_ITERS')" >&2; exit 1; }
      FPI_WRAP=${NS_FP_WRAP:-/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/code/fp_fixed_iters.py}
      FPI_CHECK=$(dirname "$FPI_WRAP")/fp_iters_check.py
      [ -f "$FPI_WRAP" ] && [ -f "$FPI_CHECK" ] || { echo "no $FPI_WRAP / $FPI_CHECK" >&2; exit 1; }
      export FPI_WRAP FPI_ITERS=$FP_ITERS  # read by foulplay_instances.sh
    fi
    FP_VENV=$FP_DIR/.venv FP_PYTHONPATH=
    [ "$GEN" != 9 ] || { FP_VENV=$FP_DIR/.venv-gen9; FP_PYTHONPATH=$G/.engine-gen9:$G/src; }
    ;;
esac
NARMS=${#ARMS[@]}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/run.log"; }

SERVER_W= SERVER_G= EVAL_W= EVAL_G= FP_W= FP_G=  # waiter pids (exit code = the command's) and session ids (to kill)
LOCAL=${NS_LOCAL:-${TMPDIR:-/tmp}/ws-fastenv-ns-$JOB}
preserve_local=0
cleanup() {
  [ -z "$EVAL_G" ] || kill -- -"$EVAL_G" 2>/dev/null
  [ -z "$FP_G" ] || kill -9 -- -"$FP_G" 2>/dev/null
  [ -z "$SERVER_G" ] || kill -- -"$SERVER_G" 2>/dev/null
  if ((preserve_local)); then
    printf 'Block data retained on %s at %s\n' "${HOSTNAME:-this node}" "$LOCAL" >&2
  else
    rm -rf -- "$LOCAL"
  fi
}
# spawn PGIDFILE CMD...: CMD in its own session, in the background; $! = a waiter whose exit code is CMD's, and
# PGIDFILE gets the session id (kill -- -ID stops CMD and its children). setsid --wait forks only when it must.
spawn() {
  local f=$1; shift
  rm -f "$f"
  setsid --wait bash -c 'echo $$ > "$0"; exec "$@"' "$f" "$@" &
}
pgid_of() {  # PGIDFILE WAITER: the session id once written (empty if the waiter exits first)
  local t
  for ((t = 0; t < 100; t++)); do [ -s "$1" ] && { cat "$1"; return; }; kill -0 "$2" 2>/dev/null || return; sleep 0.1; done
}
trap cleanup EXIT
trap 'log "signal: stopping"; exit 143' TERM INT

# ---------------------------------------------------------------- checks and manifest
NCPU=${SLURM_CPUS_ON_NODE:-$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))' 2>/dev/null || echo 0)}
if [ "$DRY" != 1 ] && [ "$NCPU" -lt "${MIN_CPUS:-1}" ]; then
  log "only $NCPU CPUs, the plan needs ${MIN_CPUS}: not running"; exit 2
fi
{
  echo "kind: netsearch-slot $NAME"
  echo "job: $JOB on $(hostname) ($NCPU cpus; cpuset $(taskset -pc $$ 2>/dev/null | sed 's/.*: //')), started $(date -u +%FT%TZ)"
  echo "plan: $OUT/plan.env sha256 $(sha256sum "$OUT/plan.env" | cut -c1-16)"
  sed 's/^/  | /' "$OUT/plan.env"
  echo "fastenv commit: $(cat "$CODE/COMMIT" 2>/dev/null || echo unknown); code sha256 (src *.py, scripts/fastenv *.py *.sh): $(cd "$CODE" && find src scripts/fastenv -maxdepth 3 \( -name '*.py' -o -name '*.sh' \) | LC_ALL=C sort | xargs cat | sha256sum | cut -c1-16)"
  if [ "$DRY" != 1 ]; then
    echo "netv2 src: $NV_LIVE/src/porygon (commit $(cat "$CODE/netv2src/COMMIT" 2>/dev/null || echo unknown)), copy sha256 $(cd "$CODE/netv2src" && find porygon -name '*.py' | LC_ALL=C sort | xargs cat | sha256sum | cut -c1-16)"
    echo "showdown: $PS"; sed 's/^/  | /' "$PS/SOURCE.txt"
    echo "  code sha256 now: $(cd "$PS" && find dist config data sim lib server -type f ! -path config/chat-plugins/seasons.json | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)"
    if [ "$GEN" = 9 ]; then ENG_DIR=$G/.engine-gen9/poke_engine; else ENG_DIR=$("$PY" -c 'import os, poke_engine; print(os.path.dirname(poke_engine.__file__))' 2>/dev/null); fi
    echo "engine: $(ls "$ENG_DIR"/*.so 2>/dev/null | head -1) sha256 $(sha256sum "$ENG_DIR"/*.so 2>/dev/null | head -1 | cut -c1-16)"
    echo "python: $PY ($("$PY" -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__)' 2>&1))"
    if [ "$FP_MODE" = 1 ]; then
      echo "foulplay: $FP_DIR commit $(git -C "$FP_DIR" rev-parse HEAD 2>/dev/null || echo unknown) (dirty: $(git -C "$FP_DIR" status --porcelain 2>/dev/null | wc -l) files); venv $FP_VENV ($("$FP_VENV/bin/python" --version 2>&1)); PYTHONPATH=$FP_PYTHONPATH"
      echo "  search-time-ms $FP_MS, search-parallelism $FP_PAR, $CONC instances per block; login patch: $(grep -o 'patched for the Porygon benchmark[^)]*' "$FP_DIR/fp/websocket_client.py" | head -1)"
      [ -z "$FP_ITERS" ] || echo "  FIXED $FP_ITERS iterations per 1000 ms of nominal budget: launcher $FPI_WRAP md5 $(md5sum < "$FPI_WRAP" | cut -c1-32), check $FPI_CHECK md5 $(md5sum < "$FPI_CHECK" | cut -c1-32)"
      echo "  poke_engine for Foul Play: $(cd "$FP_DIR" && PYTHONPATH=$FP_PYTHONPATH "$FP_VENV/bin/python" -c 'import poke_engine; print(poke_engine.__file__)' 2>&1 | tail -1)"
    fi
  fi
  echo "format: $FORMAT  seed tag: $TAG (block j: server seed ${TAG}b<j>)  block: $BLOCK_PAIRS pairs x $BLOCKS blocks, $CONC concurrent  futility: ${FUTILITY:-none (fixed n)}"
  [ -z "${SEQ_DESIGN:-}" ] || echo "sequential design: $SEQ_DESIGN md5 $(md5sum < "$SEQ_DESIGN" | cut -c1-32)"
  for spec in "$OPP" "${ARMS[@]}"; do
    echo "spec: $spec"
    base=${spec%%,*}; base=${base#netsearch:}; base=${base#lookahead:}; base=${base#deepen:}; base=${base#search:}
    [ ! -f "$base" ] || echo "  file: $(readlink -f "$base") $(stat -L -c '%s bytes, mtime %y' "$base") sha256 $(sha256sum "$base" | cut -c1-64)"
    [ "$DRY" = 1 ] || [ "$spec$FP_MODE" = "${OPP}1" ] || echo "  check: $("$PY" "$CODE/scripts/fastenv/netsearch_h2h.py" --check "$spec" 2>&1 | tail -2 | tr '\n' ' ')"
  done
} > "$OUT/manifest.txt" 2>&1
cat "$OUT/manifest.txt"

# ---------------------------------------------------------------- servers and blocks
if [ "$DRY" != 1 ]; then
  if [ "${NS_PREREAD:-1}" = 1 ]; then
    log "pre-reading the Python environment"
    SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    ENG_READ=$G/.engine-gen9; [ "$GEN" = 9 ] || ENG_READ=$SITE/poke_engine
    timeout 1800 find "$SITE"/{torch,poke_env,websockets,numpy} "$ENG_READ" -type f \( -name '*.py' -o -name '*.so*' \) \
      -print0 2>/dev/null | xargs -0 -P4 -n64 cat > /dev/null 2>&1 || true
  fi
  if [ "$FP_MODE" = 1 ]; then
    [ -x "$FP_VENV/bin/python" ] || { log "no Foul Play venv $FP_VENV"; exit 1; }
    grep -q "patched for the Porygon benchmark" "$FP_DIR/fp/websocket_client.py" || { log "Foul Play's local login is not patched"; exit 1; }
    if [ "${NS_PREREAD:-1}" = 1 ]; then
      timeout 1800 find "$FP_VENV" "$FP_DIR/fp" -type f \( -name '*.py' -o -name '*.so*' \) -print0 2>/dev/null |
        xargs -0 -P4 -n64 cat > /dev/null 2>&1 || true
    fi
  fi
  PORT=
  for ((p = 52008 + (${SLURM_JOB_ID:-$$} % 800) * 16, i = 0; i < 8; i++, p++)); do
    if python3 -c "import socket, sys; s = socket.socket(); s.bind(('', $p)); s.close()" 2>/dev/null; then PORT=$p; break; fi
  done
  [ -n "$PORT" ] || { log "no free port"; exit 1; }
  log "port $PORT"
fi

start_server() {  # DIR SEED: a duplicate-battle server on $PORT logging to DIR/battles.jsonl
  local dir=$1 seed=$2 t
  local -a replay_flags=()
  if [ "${CAPTURE_REPLAYS:-0}" = 1 ]; then
    mkdir -p "$dir/replays" || return 1
    replay_flags=(--require "$CODE/scripts/fastenv/capture_bench_replays.js")
  fi
  (cd "$PS" && spawn "$dir/server.pgid" env PORYGON_DUPLICATE="$seed" PORYGON_DUPLICATE_LOG="$dir/battles.jsonl" \
     PORYGON_DUPLICATE_GROUP='^pa' PORYGON_REPLAY_DIR="$dir/replays" \
     node "${replay_flags[@]}" pokemon-showdown start --skip-build --no-security "$PORT" \
     < /dev/null > "$dir/showdown.log" 2>&1; wait $!) &
  SERVER_W=$!
  SERVER_G=$(pgid_of "$dir/server.pgid" "$SERVER_W")
  for ((t = 0; t < 2400; t++)); do
    grep -q listening "$dir/showdown.log" 2>/dev/null && break
    kill -0 "$SERVER_W" 2>/dev/null || { log "server died: $(tail -3 "$dir/showdown.log")"; return 1; }
    sleep 0.5
  done
  grep -q listening "$dir/showdown.log" || { log "server on $PORT not listening"; return 1; }
  # the first connection loads the server's connection code (slow disk): open one before the players do
  "$PY" - "$PORT" <<'PYEOF' || log "warning: no websocket handshake on $PORT"
import asyncio, sys
import websockets

async def warm(port: int) -> None:
    for _ in range(60):
        try:
            async with websockets.connect(f"ws://localhost:{port}/showdown/websocket", open_timeout=60):
                return
        except Exception:
            await asyncio.sleep(5)
    raise SystemExit(f"port {port}: no handshake")

asyncio.run(asyncio.wait_for(warm(int(sys.argv[1])), 1800))
PYEOF
}

stop_server() {
  [ -n "$SERVER_W" ] || return 0
  [ -z "$SERVER_G" ] || kill -- -"$SERVER_G" 2>/dev/null
  for ((t = 0; t < 60; t++)); do kill -0 "$SERVER_W" 2>/dev/null || break; sleep 0.5; done
  [ -z "$SERVER_G" ] || kill -9 -- -"$SERVER_G" 2>/dev/null
  wait "$SERVER_W" 2>/dev/null
  SERVER_W= SERVER_G=
}

play_block() {  # K J: arm K's block J (node-local, then copied to OUT/arm-K/block-J); returns the client's exit code
  local k=$1 j=$2 spec=${ARMS[$(($1 - 1))]} dir=$LOCAL/arm-$1/block-$2 seed=${TAG}b$2 rc waited=0
  local n=$((2 * BLOCK_PAIRS)) tag=${JOB}a$1b$2
  rm -rf "$dir"; mkdir -p "$dir" "$OUT/arm-$k"
  case "$spec" in netsearch:*|lookahead:*|deepen:*) spec="$spec,log=$dir/gate.jsonl" ;; esac
  local opp=$OPP  # a netsearch: / lookahead: opponent (re-freeze R) logs its own gate decisions too
  case "$opp" in netsearch:*|lookahead:*|deepen:*) opp="$opp,log=$dir/gate-opp.jsonl" ;; esac
  if [ "$DRY" = 1 ]; then
    $SLOT fake "$dir" --games "$n" --p "${DRY_P[$(($1 - 1))]}" --a "pa$tag" --seed "$seed" > "$dir/evaluate.log" 2>&1
    rc=$?
  else
    run_block "$dir" "$seed" "$spec" "$n" "$tag"; rc=$?
  fi
  local published=$OUT/arm-$k/block-$j incoming=$OUT/arm-$k/block-$j.part
  preserve_local=1
  if [ -e "$incoming" ] || [ -e "$published" ] ||
      ! cp -a -- "$dir" "$incoming" || ! mv -T -- "$incoming" "$published"; then
    log "archive publication failed during arm $k block $j; retained source $dir"
    return 1
  fi
  preserve_local=0
  rm -rf -- "$dir"
  return "$rc"
}

start_fp() {  # DIR TAG: CONC Foul Play instances fp<TAG>x<i> on $PORT, waits until all are up; names in FP_NAMES
  local dir=$1 tag=$2 i t
  FP_NAMES=()
  for ((i = 0; i < CONC; i++)); do FP_NAMES+=("fp${tag}x$i"); done
  mkdir -p "$dir/fp"
  spawn "$dir/fp.pgid" bash "$CODE/scripts/fastenv/foulplay_instances.sh" "$FP_DIR" "$FP_VENV" "$FP_PYTHONPATH" "$PORT" \
    "$FORMAT" "$FP_MS" "$FP_PAR" "$dir/fp" "${FP_NAMES[@]}"
  FP_W=$!
  FP_G=$(pgid_of "$dir/fp.pgid" "$FP_W")
  for ((i = 0; i < CONC; i++)); do  # importing on a slow shared disk can take minutes
    for ((t = 0; t < 1800; t++)); do grep -qs "Waiting for a" "$dir/fp/${FP_NAMES[$i]}.log" && continue 2; sleep 1; done
    log "Foul Play instance ${FP_NAMES[$i]} did not start: $(tail -3 "$dir/fp/${FP_NAMES[$i]}.log" 2>/dev/null | tr '\n' ' ')"
    return 1
  done
}

stop_fp() {  # kill the instances' session; compress their logs (chatty) before the block is copied
  [ -n "$FP_W" ] || return 0
  [ -z "$FP_G" ] || kill -- -"$FP_G" 2>/dev/null
  sleep 2
  [ -z "$FP_G" ] || kill -9 -- -"$FP_G" 2>/dev/null
  wait "$FP_W" 2>/dev/null
  FP_W= FP_G=
  local f
  for f in "$1"/fp/*.log; do [ -f "$f" ] || continue; grep -c "restarting" "$f" | sed "s|^|$(basename "$f"): restarts |"; gzip -f "$f"; done \
    > "$1/fp/restarts.txt" 2>&1
}

iters_check() {  # DIR: wsp's iteration check on the block's Foul Play logs (FP_ITERS set) -> DIR/ITERS_OK | ITERS_MISMATCH
  local msg
  [ -n "${FP_ITERS:-}" ] || return 0
  if msg=$("$PY" -I "$FPI_CHECK" "$FP_ITERS" "$1"/fp/*.log 2>&1); then echo "$(date -u +%FT%TZ) $msg" > "$1/ITERS_OK"; return 0; fi
  rm -f "$1/ITERS_OK"; echo "$(date -u +%FT%TZ) $msg" > "$1/ITERS_MISMATCH"
  echo "$(date -u +%FT%TZ) arm $k block $j: $msg" >> "$OUT/ITERS_MISMATCH"
  log "ITERS MISMATCH in arm $k block $j: $msg"
  return 1
}

run_block() {  # DIR SEED SPEC GAMES TAG: server + client for one block
  local dir=$1 seed=$2 spec=$3 n=$4 tag=$5 rc waited=0
  start_server "$dir" "$seed" || return 1
  if [ "$FP_MODE" = 1 ]; then
    start_fp "$dir" "$tag" || { stop_fp "$dir"; stop_server; return 1; }
    spawn "$dir/client.pgid" "$PY" "$CODE/scripts/vs_foulplay.py" "$spec" --player spec --port "$PORT" \
      --opponents "${FP_NAMES[@]}" --total "$n" --name-prefix "pa$tag" --results "$dir/results.jsonl" \
      --summary "$dir/summary.json" --format "$FORMAT" > "$dir/evaluate.log" 2>&1
  else
    spawn "$dir/client.pgid" env PORYGON_DUPLICATE="$seed" PORYGON_DUPLICATE_LOG="$dir/battles.jsonl" \
      PORYGON_DUPLICATE_GROUP='^pa' "$PY" "$CODE/scripts/fastenv/netsearch_h2h.py" "$spec" "$opp" --n-battles "$n" \
      --port "$PORT" --format "$FORMAT" --out "$dir" --concurrency "$CONC" --name-tag "$tag" --print-every 10 \
      > "$dir/evaluate.log" 2>&1
  fi
  EVAL_W=$!
  EVAL_G=$(pgid_of "$dir/client.pgid" "$EVAL_W")
  while kill -0 "$EVAL_W" 2>/dev/null; do
    sleep 10; waited=$((waited + 10))
    if [ "$FP_MODE" = 1 ] && [ $((waited % 300)) = 0 ] && ! iters_check "$dir"; then
      log "arm $k block $j: stopping the client (iteration check)"
      [ -z "$EVAL_G" ] || kill -- -"$EVAL_G" 2>/dev/null; sleep 20; [ -z "$EVAL_G" ] || kill -9 -- -"$EVAL_G" 2>/dev/null
      break
    fi
    if [ -e "$OUT/STOP_NOW" ] || [ "$waited" -ge $((BLOCK_TIMEOUT_MIN * 60)) ]; then
      log "arm $k block $j: killing the client after ${waited}s ($( [ -e "$OUT/STOP_NOW" ] && echo STOP_NOW || echo timeout))"
      [ -z "$EVAL_G" ] || kill -- -"$EVAL_G" 2>/dev/null; sleep 20; [ -z "$EVAL_G" ] || kill -9 -- -"$EVAL_G" 2>/dev/null
      break
    fi
  done
  wait "$EVAL_W"; rc=$?
  EVAL_W= EVAL_G=
  [ "$FP_MODE" != 1 ] || [ -e "$OUT/ITERS_MISMATCH" ] || iters_check "$dir"  # the games since the last check
  [ "$FP_MODE" != 1 ] || stop_fp "$dir"
  stop_server
  return $rc
}

log "start: $NARMS arms x $BLOCKS blocks of $BLOCK_PAIRS pairs vs $OPP (tag $TAG)"
for ((j = 1; j <= BLOCKS; j++)); do
  for ((r = 0; r < NARMS; r++)); do
    k=$(( (r + j - 1) % NARMS + 1 ))  # round j starts with arm j (mod the number of arms)
    [ ! -e "$OUT/arm-$k/STOPPED" ] || continue
    [ ! -e "$OUT/STOP" ] && [ ! -e "$OUT/STOP_NOW" ] || { log "stop file: ending the run"; break 2; }
    log "arm $k block $j: start (seed ${TAG}b$j)"
    play_block "$k" "$j"; rc=$?
    games=$(grep -vc '"status": "no_accept"' "$OUT/arm-$k/block-$j/results.jsonl" 2>/dev/null); games=${games:-0}
    log "arm $k block $j: client exit $rc, $games games: $(tail -1 "$OUT/arm-$k/block-$j/evaluate.log" 2>/dev/null)"
    if [ -e "$OUT/ITERS_MISMATCH" ]; then
      touch "$OUT/HARNESS_FAIL"; log "HARNESS FAILURE: Foul Play's iteration check failed in arm $k block $j (void)"
      break 2
    fi
    if [ "$rc" != 0 ] && [ "$games" -lt $((2 * BLOCK_PAIRS * 9 / 10)) ]; then
      [ -e "$OUT/STOP_NOW" ] || { touch "$OUT/HARNESS_FAIL"; log "HARNESS FAILURE in arm $k block $j: the run stops (void; replay after the fix)"; }
      break 2
    fi
    $SLOT look "$OUT" "$k" --blocks-max "$BLOCKS" ${FUTILITY:+--futility "$FUTILITY"} | tee -a "$OUT/run.log"
    [ "${PIPESTATUS[0]}" != 20 ] || { touch "$OUT/arm-$k/STOPPED"; log "arm $k: FUTILITY stop after block $j"; }
    if [ -n "${SEQ_DESIGN:-}" ]; then  # wsp's group-sequential look on the arm's blocks so far, in block order
      seqf=()
      for ((b = 1; b <= j; b++)); do [ ! -f "$OUT/arm-$k/block-$b/battles.jsonl" ] || seqf+=("$OUT/arm-$k/block-$b/battles.jsonl"); done
      "$PY" "$CODE/scripts/fastenv/vendor/seq_monitor.py" "${seqf[@]}" --design "$SEQ_DESIGN" --a-prefix pa --order sequential \
        --final --json --stop-file "$OUT/arm-$k/SEQ_DECISION" > "$OUT/arm-$k/seq-look-$j.txt" 2>&1
      src=$?
      log "arm $k seq look after block $j (rc $src): $(grep -E '^DECISION' "$OUT/arm-$k/seq-look-$j.txt" | head -1)"
      case $src in
        0) ;;
        10|20) touch "$OUT/arm-$k/STOPPED"; log "arm $k: sequential $( [ "$src" = 10 ] && echo SUCCESS || echo FUTILITY ) stop after block $j" ;;
        *) touch "$OUT/HARNESS_FAIL"; log "HARNESS FAILURE: seq_monitor.py exit $src on arm $k (void)"; break 2 ;;
      esac
    fi
  done
done
$SLOT report "$OUT" --json "$OUT/result.json" | tee "$OUT/result.txt"
log "done"
