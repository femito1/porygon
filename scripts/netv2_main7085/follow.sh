#!/usr/bin/env bash
# follow.sh wait | more LIST WORKERS : what comes after TERAMATCH on its card (DECISION-2.md, section 3), without a person. NEVER replace this file while a step runs from it (the home disk is NFS: the step dies): steps run from copies of their own.
# wait: a step in the A40's job, whose outer script is held so that the old training line does not start. Reads TERAMATCH's verdict. ADVANCE: prepares TERASEARCH.md (one shard with the start networks, the worlds, the folders tera and control)
# and plays it. Then, whatever the verdict (NO VERDICT: without SIXTURNS), it helps with MAIN7085 and prepares SIXTURNS.md (timing, folder six) and plays it. While the challenger is not ready yet, it goes on with SIXTURNS, and gives way as
# soon as it is. At the end it does `more`. more: another machine helps with whatever is registered, and when all of it is played it plays netv2_moves; it ends with 0 only when every shard of every registered list is there.
# What is done is read from the lists and the folders done/, never from messages (DECISION-7.md, section 4). A player that fails ends this script with 1. No score is computed here.
set -uo pipefail; ulimit -Su hard; S=${F_HOME:-/homes/fr1226/porygon-runs}; M=$S/main7085 TM=$S/teramatch PY=${F_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}; ME=$1; W=${F_WAIT:-60} X=$(realpath "$0")
say() { echo "$(date -u +%FT%TZ) follow $ME ($(hostname -s)): $*" | tee -a "$M/STATUS"; }
die() { say "ENDED EARLY: $*"; exit 1; }
dir() { [ "$1" = moves ] && echo "$S/moves" || echo "$M/$1"; }
there() { [ -e "$(dir "$1")/REGISTRATION.sha256" ]; }
full() { local d x n=0; d=$(dir "$1"); [ -s "$d/tasks-front.txt" ] || return 1; while read -r x _; do [ -e "$d/done/$x.jsonl.gz" ] || return 1; n=$((n + 1)); done < "$d/tasks-front.txt"; [ "$n" -gt 0 ]; }  # every shard of its list is there
play() {  # play FOLDER LIST WORKERS : until it is full; not registered yet: nothing. Waits for another player of the same folder on this machine
  local d; d=$(dir "$1"); there "$1" && ! full "$1" || return 0; (flock 8) 8>> "$d/lock-$(hostname -s)"; ! full "$1" || return 0
  bash "$M/code/scripts/netv2_main7085/play.sh" "$d" "$2" "$3" 8>&- 9>&- && full "$1" || { say "the player of $1 failed"; return 1; }; }
meanwhile() {  # meanwhile FOLDER LIST WORKERS OTHER : plays FOLDER, but only until OTHER is registered; every worker ends the shard it is at
  local d p; d=$(dir "$1"); there "$1" && ! full "$1" && ! there "$4" || return 0; (flock 8) 8>> "$d/lock-$(hostname -s)"; rm -f "$d/STOP-$2"
  bash "$M/code/scripts/netv2_main7085/play.sh" "$d" "$2" "$3" 8>&- 9>&- & p=$!
  while kill -0 "$p" 2>/dev/null; do
    if there "$4"; then say "$4 is ready and comes first"; touch "$d/STOP-$2"; while pgrep -P "$p" -f deep_worker.sh > /dev/null; do sleep "$W"; done; kill "$p" 2>/dev/null; wait "$p"; rm -f "$d/STOP-$2"; return 0; fi
    sleep "$W"
  done; wait "$p" && full "$1" || { say "the player of $1 failed"; return 1; }; }
verdict() { grep -oE '^(ADVANCE|CLOSED|UNDECIDED|NO VERDICT)' "$TM/eval/RESULT.txt" 2>/dev/null | head -n 1; }
slow() { [ -s "$M/six.json" ] && ! "$PY" -c "import json, sys; sys.exit(not json.load(open(sys.argv[1]))['fits'])" "$M/six.json"; }  # SIXTURNS was closed by its timing
due() { local v; v=$(verdict); echo sight challenger; [ "$v" != ADVANCE ] || echo tera control; [ "$v" = "NO VERDICT" ] || slow || echo six; }  # what has to be full before netv2_moves
promote() {  # promote CHECK FOLDER : on the machine with 24 cores, as soon as FOLDER's match is whole and before anything that comes after it: its score, the check against Foul Play, the arena trial's program (netv2_harm/promote.sh). Its faults do not stop the matches
  [ "$(env -u OMP_NUM_THREADS nproc)" -ge "${F_CORES:-24}" ] && [ -e "$S/promote/promote.sh" ] && [ ! -e "$S/promote/$1/DONE" ] && full sight && full "$2" || return 0
  local c=$S/promote/promote-$(hostname -s)-$$.sh; cp "$S/promote/promote.sh" "$c" && bash "$c" "$1" || say "the promotion of $1 stands still, see promote/STATUS"; rm -f "$c"; }
quiet() { [ -z "$(find "$M/beat-follow" -mmin -60 2>/dev/null)" ]; }  # nobody prepares anything: no `wait` has given a sign of life for an hour
if [ "$ME" = more ]; then
  while :; do
    for x in sight challenger; do play $x "$2" "$3" || exit 1; done; promote MAIN7085 challenger
    for x in tera control six; do play $x "$2" "$3" || exit 1; done; promote SIXTURNS six
    open=""; for x in $(due); do full "$x" || open="$open $x"; done
    if [ -z "$open" ] || quiet; then [ -z "$open" ] || ! there moves || full moves || say "netv2_moves goes first: nobody prepares$open"; play moves "$2" "$3" || exit 1; fi
    if [ -z "$open" ]; then say "nothing is left, also for follow wait (all games are there)"; exit 0; fi  # job.sbatch on dove02 looks for these words
    sleep "$W"
  done; fi
exec 9> "$M/lock-follow"; flock -n 9 || { echo "already runs"; exit 1; }; N=${F_WORKERS:-12}
(while kill -0 $$ 2>/dev/null; do touch "$M/beat-follow"; sleep "$W"; done) > /dev/null 2>&1 9>&- &
until [ -e "$TM/DONE" ]; do [ ! -e "$TM/FAILED" ] || die "TERAMATCH: $(head -c 200 "$TM/FAILED")"; sleep "$W"; done
v=$(verdict); [ -n "$v" ] || die "no verdict in RESULT.txt"; say "TERAMATCH: $v"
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
  folder tera "$TM/tera/cd/final.pt" W; folder control "$TM/control/cd/final.pt"; play tera front "$N" && play control front "$N" || die "TERASEARCH"; say "TERASEARCH: played"
fi
play sight front "$N" || die "MAIN7085"
if [ "$v" != "NO VERDICT" ]; then program
  if [ ! -e "$M/six.json" ]; then say "SIXTURNS: measures the time"; time_ "$M/sight/net.pt" "$M/sight/net.pt" "$M/six.tmp" '{"weights": [0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666]}' 80 > "$M/six.log" 2>&1 && mv "$M/six.tmp" "$M/six.json" || die "timing: $(tail -n 1 "$M/six.log" | cut -c1-300)"; fi
  if slow; then say "SIXTURNS: CLOSED by its first gate, it thinks longer than the live search: $(tr -d '\n ' < "$M/six.json" | cut -c1-400)"; else folder six "$M/sight/net.pt" H; meanwhile six front "$N" challenger || die "SIXTURNS"; fi
fi
until there challenger; do sleep "$W"; done; play challenger back "$N" || die "MAIN7085"
play six front "$N" || die "SIXTURNS"; exec bash "$X" more front "$N" 9>&-
