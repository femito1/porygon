#!/usr/bin/env bash
# late.sh : netv2_arena/WHERE2.md on spare cores of a match machine: the program is copied to /tmp, P processes at once, results to ~/porygon-runs/late
set -uo pipefail; ulimit -Su hard; S=/homes/fr1226/porygon-runs R=$S/late PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; T=/tmp/fr1226-late; mkdir -p "$T"
say() { echo "$(date -u +%FT%TZ) $*" >> "$R/STATUS"; }
[ -d "$T/code" ] || { cp -r "$S/moves/code" "$T/code.tmp" && mkdir -p "$T/code.tmp/scripts/netv2_arena" && cp "$R"/{values,mirror,late}.py "$T/code.tmp/scripts/netv2_arena/" && mv "$T/code.tmp" "$T/code"; } || exit 1
cp "$S/moves/net.pt" "$T/net.pt"; [ "$(sha256sum "$T/net.pt" | cut -c1-16)" = 7969697382c42b9d ] || { say "STOPPED: network"; exit 1; }
[ -e "$T/results.jsonl" ] || { head -n "$(cat "$R/GAMES")" "$S/bot/live/results.jsonl" > "$T/results.jsonl"; cp -r "$S/bot/live/streams" "$T/streams"; }
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/code/src:$T/code"; cd "$T/code" || exit 1
say "starts on $(hostname -s): $(wc -l < "$T/results.jsonl") games, $(ls "$T/streams" | wc -l) records"; pids=()
for k in 0 1 2 3 4 5 6 7; do while [ "$(jobs -rp | wc -l)" -ge "${P:-8}" ]; do sleep 2; done; (
  [ -e "$T/a$k.done" ] || { rm -f "$T/a$k.jsonl"; nice -n 19 "$PY" -m scripts.netv2_arena.values "$T/net.pt" "$T/streams" "$T/results.jsonl" femito-porygon "$T/a$k.jsonl" $k 8 2> "$T/a$k.err" && touch "$T/a$k.done"; } || exit 1
  [ -e "$T/m$k.done" ] || { rm -f "$T/m$k.jsonl"; nice -n 19 "$PY" -m scripts.netv2_arena.mirror "$T/net.pt" 500 $((8463000 + k)) "$T/m$k.jsonl" 2> "$T/m$k.err" && touch "$T/m$k.done"; } || exit 1 ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || { say "STOPPED: $(tail -qn 1 "$T"/*.err | grep . | head -n 2 | tr '\n' ' ' | cut -c1-300)"; exit 1; }; done
[ "$(cat "$T"/a?.jsonl | wc -l)" -ge $(($(wc -l < "$T/results.jsonl") * 98 / 100)) ] && [ "$(cat "$T"/m?.jsonl | wc -l)" -ge 3960 ] || { say "STOPPED: $(cat "$T"/a?.jsonl | wc -l) and $(cat "$T"/m?.jsonl | wc -l) games"; exit 1; }
"$PY" scripts/netv2_arena/late.py "$T"/a?.jsonl -- "$T"/m?.jsonl > "$R/RESULT.tmp" && mv "$R/RESULT.tmp" "$R/RESULT.txt"; say "DONE: $(head -n 1 "$R/RESULT.txt")"
