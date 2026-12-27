#!/usr/bin/env bash
# Keep Porygon online on pkmn.bot. NET: the network. ARENA_ENV: a private file (mode 600, outside the repository) with ARENA_BOT_NAME and ARENA_BOT_TOKEN.
# Stop it with TERM to this script (its process number is in $ARENA_OUT/run.pid): the current battles are finished first; a second TERM quits at once. One process per bot: a second login closes the first.
set -uo pipefail
cd "$(dirname "$0")/../.."; root=$PWD
net=${1:?network}; : "${ARENA_ENV:?private file}"; out=${ARENA_OUT:?results folder}; shift  # only arena.py reads the private file
export PYTHONPATH="$root:$root/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pid= stop=; echo $$ > "$out/run.pid" || true
if [ -n "${ARENA_LOG:-}" ]; then  # the log goes through a pipe to a program of its own: a slow, full or dead shared disk must neither hold up nor end the bot
  exec > >(exec "${PORYGON_PYTHON:-python}" "$root/scripts/pkmnbot/log_pipe.py" "$ARENA_LOG") 2>&1
fi
trap 'stop=1; [ -z "$pid" ] || kill -TERM "$pid"' TERM INT
while [ -z "$stop" ]; do
  "${PORYGON_PYTHON:-python}" -m scripts.pkmnbot.arena "$net" --results "$out/results.jsonl" "$@" & pid=$!
  while wait "$pid"; rc=$?; kill -0 "$pid" 2>/dev/null; do :; done  # a signal ends wait early
  [ "$rc" = 0 ] || [ "$rc" = 3 ] || [[ " $* " = *" --check "* ]] && exit "$rc"
  [ -n "$stop" ] || { echo "$(date -u +%FT%TZ) exit $rc, starting again in 20 s"; sleep 20; }
done
