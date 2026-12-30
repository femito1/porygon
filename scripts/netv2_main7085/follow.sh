#!/usr/bin/env bash
# follow.sh wait | more LIST WORKERS : what comes after TERAMATCH on its card (DECISION-2.md, section 3), without a person.
# wait: a step in the A40's job, whose outer script is held so that the old training line does not start. Reads TERAMATCH's verdict. ADVANCE: prepares TERASEARCH.md (one shard with the start networks, the worlds, the folders tera and control)
# and plays it. CLOSED or UNDECIDED: helps with MAIN7085, then prepares SIXTURNS.md (timing, folder six) and plays it. NO VERDICT: only MAIN7085. more: another machine helps with whatever is registered, and when all of it is played it plays netv2_moves. No score is computed here.
set -uo pipefail; ulimit -Su hard; S=${F_HOME:-/homes/fr1226/porygon-runs}; M=$S/main7085 TM=$S/teramatch PY=${F_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}; ME=$1; W=${F_WAIT:-60}
say() { echo "$(date -u +%FT%TZ) follow $ME ($(hostname -s)): $*" | tee -a "$M/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
full() { local n; n=$(cat "$M/$1/tasks-front.txt" 2>/dev/null | wc -l); [ "$n" -gt 0 ] && [ "$(ls "$M/$1/done" 2>/dev/null | wc -l)" -ge "$n" ]; }
play() { [ -e "$M/$1/REGISTRATION.sha256" ] || return 0; ! full "$1" || return 0; bash "$M/code/scripts/netv2_main7085/play.sh" "$M/$1" "$2" "$3"; }  # play FOLDER LIST WORKERS
if [ "$ME" = more ]; then for x in sight challenger tera control six; do play $x "$2" "$3"; done
  [ -e "$S/moves/REGISTRATION.sha256" ] || exit 0  # netv2_moves/PREREG.md: only after all of the above, which the card of `wait` prepares
  until grep -qE 'follow wait .*(all games are there|CLOSED, slower|STOPPED|TERAMATCH: NO VERDICT)' "$M/STATUS"; do sleep "$W"; for x in tera control six; do play $x "$2" "$3"; done; done
  bash "$M/code/scripts/netv2_main7085/play.sh" "$S/moves" "$2" "$3"; exit; fi
exec 9> "$M/lock-follow"; flock -n 9 || { echo "already runs"; exit 1; }; N=${F_WORKERS:-12}
until [ -e "$TM/DONE" ]; do [ ! -e "$TM/FAILED" ] || die "TERAMATCH: $(head -c 200 "$TM/FAILED")"; sleep "$W"; done
v=$(grep -oE '^(ADVANCE|CLOSED|UNDECIDED|NO VERDICT)' "$TM/eval/RESULT.txt" | head -n 1); [ -n "$v" ] || die "no verdict in RESULT.txt"; say "TERAMATCH: $v"
while pgrep -u "$USER" -f 'porygon.v2.train |spd_h2h_tera.py run' > /dev/null; do sleep "$W"; done
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1
program() {  # code2: MAIN7085's program with the task list, the shard check and the timing tool of these two tests
  [ -d "$M/code2" ] || { rm -rf "$M/code2.tmp"; cp -r "$M/code" "$M/code2.tmp" && cp "$M"/new2/deep_{tasks,score}.py "$M/code2.tmp/scripts/netv2_ledger/" && mkdir -p "$M/code2.tmp/scripts/netv2_size" && cp "$M/new2/time_worlds.py" "$M/code2.tmp/scripts/netv2_size/" && mv "$M/code2.tmp" "$M/code2"; } || die "code2"
  export PYTHONPATH="$M/code2/src:$M/code2"; cd "$M/code2" || die "code2"; }
folder() {  # folder NAME NETWORK [PREFIX] : ready to be played by play.sh
  local d=$M/$1; [ ! -e "$d/REGISTRATION.sha256" ] || return 0; mkdir -p "$d"/{claims,parts,done}; cp "$2" "$d/net.pt" && cmp -s "$2" "$d/net.pt" || die "$1: network"; ln -sfn ../code2 "$d/code"
  "$PY" scripts/netv2_ledger/deep_tasks.py main7085 ${3:-} > "$d/tasks-front.txt" && ! grep -q unknown "$d/tasks-front.txt" && [ "$(wc -l < "$d/tasks-front.txt")" = 750 ] && tac "$d/tasks-front.txt" > "$d/tasks-back.txt" || die "$1: lists"
  (cd "$d" && { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "$1: registration"; say "$1: registered, $(sha256sum "$d/net.pt" | cut -c1-16)"; }
time_() { "$PY" -m scripts.netv2_size.time_worlds time "$S/counter-new/requests.json.gz" "$S/counter-new/trial3-arms.json" "$@"; }
if [ "$v" = ADVANCE ]; then program
  if [ ! -e "$M/tera-same" ]; then rm -rf "$M/checks2"; mkdir -p "$M/checks2"; pids=()  # the start networks are the same function: the same games
    for x in control tera; do "$PY" -m scripts.netv2_ledger.deep --net "$TM/$x.pt" --seed 8298000 --pairs 4 --worlds 64 --depth 8 --mean --fast --foe-depth 4 --foe-net "$M/P3.pt" --first 1.0 --later 1.0 --other "$M/P4.pt" --device cuda --out "$M/checks2/$x.jsonl" 2> "$M/checks2/$x.err" < /dev/null & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p" || die "the start networks: $(tail -qn 1 "$M"/checks2/*.err | tr '\n' ' ')"; done
    "$PY" "$M/new2/near.py" "$M/checks2/control.jsonl" "$M/checks2/tera.jsonl" || die "the search does not treat the two start networks alike"; touch "$M/tera-same"; say "the start networks play the same games"; fi
  if [ ! -e "$M/code2/scripts/netv2_ledger/TERA_WORLDS" ]; then say "measures the worlds"; time_ "$TM/control/cd/final.pt" "$TM/tera/cd/final.pt" "$M/tera-worlds.json" > "$M/tera-worlds.log" 2>&1 || die "timing: $(tail -n 1 "$M/tera-worlds.log" | cut -c1-300)"
    "$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['worlds'])" "$M/tera-worlds.json" > "$M/w.tmp" && mv "$M/w.tmp" "$M/code2/scripts/netv2_ledger/TERA_WORLDS" || die "worlds"; say "tera searches with $(cat "$M/code2/scripts/netv2_ledger/TERA_WORLDS") worlds"; fi
  folder tera "$TM/tera/cd/final.pt" W; folder control "$TM/control/cd/final.pt"; play tera front "$N"; play control front "$N"; say "TERASEARCH: all games are there"; exit 0
fi
play sight front "$N"; until [ -e "$M/challenger/REGISTRATION.sha256" ]; do sleep "$W"; done; play challenger back "$N"; [ "$v" != "NO VERDICT" ] || exit 0
program; if [ ! -e "$M/six.json" ]; then say "SIXTURNS: measures the time"; time_ "$M/sight/net.pt" "$M/sight/net.pt" "$M/six.tmp" '{"weights": [0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666]}' 80 > "$M/six.log" 2>&1 && mv "$M/six.tmp" "$M/six.json" || die "timing: $(tail -n 1 "$M/six.log" | cut -c1-300)"; fi
if "$PY" -c "import json, sys; sys.exit(not json.load(open(sys.argv[1]))['fits'])" "$M/six.json"; then folder six "$M/sight/net.pt" H; play six front "$N"; say "SIXTURNS: all games are there"; else say "SIXTURNS: CLOSED, slower than the live search: $(tr -d '\n ' < "$M/six.json" | cut -c1-400)"; fi
