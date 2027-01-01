#!/usr/bin/env bash
# match.sh all WORKERS | help WORKERS : the match of MATCH-PREREG.md inside an allocation that trains nothing. all (one machine, its card idle): prepare -> worlds for equal thinking time -> smoke -> stage 1 -> the look (LOOK1.txt) -> stage 2 ->
# scored once -> RESULT.txt. help (any number of other machines): the first of them plays two finished shards of MOVES again without the option; then the usual search's shards, which do not wait for the timing; then everything from the end of
# the lists. May be started again: finished steps and shards stay. The driver is netv2_counter/run.sh's.
set -uo pipefail; ulimit -Su hard
S=/homes/fr1226/porygon-runs; D=${MATCH_DIR:-$S/deduce-match}; NEW=$S/deduce-match-new; BASE=$S/deduce/code-a; M=$S/moves; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; H=$(hostname -s); ME=$1 N=${2:-12}; R=$D/run
mkdir -p "$D" || exit 1; exec 9> "$D/lock-$ME$([ "$ME" = all ] || echo "-$H")"; flock -n 9 || { echo "already runs"; exit 1; }  # one "all" on all machines, one "help" on each
say() { echo "$(date -u +%FT%TZ) deduce $ME ($H): $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
(while kill -0 $$ 2>/dev/null; do touch "$D/beat-$ME-$H"; sleep 60; done) 9>&- &  # a sign of life: the claims of a machine without one for 20 minutes are free again
lives() { [ -n "$(find "$D" -maxdepth 1 -name "beat-$1" -mmin -"${2:-20}")" ]; }  # lives NAME [MINUTES]
main() { lives "all-*" 360 || die "the main driver gave no sign of life for six hours"; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || die "$1: not the registered file"; }
have() { local n=0 x; while read -r x _; do [ ! -e "$R/done/$x.jsonl.gz" ] || n=$((n + 1)); done < "$R/tasks-$1.txt"; echo $n; }
takes() { local t="$D/.space-$H" n=0; until head -c 50M /dev/zero > "$t" 2>/dev/null && [ "$(stat -c %s "$t" 2>/dev/null)" = 52428800 ]; do rm -f "$t"; n=$((n + 1)); [ $((n % 12)) != 1 ] || say "the home disk is full: waiting"; sleep 300; done; rm -f "$t"; }
play() { local c w; for c in "$R"/claims/*; do [ -d "$c" ] && [ ! -e "$R/done/${c##*/}.jsonl.gz" ] || continue
    w=$(cut -d' ' -f1 "$c/who" 2>/dev/null); w=${w%%.*}; [ "$w" = "$H" ] || { [ -n "$w" ] && ! lives "*-$w"; } || [ -n "$(find "$c" -maxdepth 0 -mmin +240)" ] || continue  # its own of an earlier round, a dead machine's, or too old
    rm -r "${c:?}"; done
  bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$R" "$1" "$N" 0 9>&- & wait $!; }
rounds() { local last=-1 still=0 now all; all=$(wc -l < "$R/tasks-$1.txt"); [ "$all" -gt 0 ] || die "list $1"
  while now=$(have "$1"); [ "$now" -lt "$all" ]; do takes; play "$1"; now=$(have "$1"); [ "$now" -lt "$all" ] || break; [ "$now" = "$last" ] && still=$((still + 1)) || { still=0; last=$now; }; [ $still -lt 60 ] || die "nothing new in $still rounds: $now of $all"; sleep 120; done; }
register() { (cd "$R" && { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "registration"; }
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1

if [ "$ME" = help ]; then until [ -e "$D/PREPARED" ]; do sleep 20; main; done; cd "$D/code" || die "code"
  if [ ! -e "$D/CHECKED" ] && [[ $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) == *T4* ]] && mkdir "$D/checking" 2>/dev/null; then  # MOVES' shards that a T4 played: without the option every record but the settings has to be the same
    mkdir -p "$D/checks"; pids=(); for s in moves-P3-149 moves-G-149; do (read -r _ _ seed pairs rest < <(grep -h "^$s deep " "$M/tasks-front.txt"); f="$D/checks/$s.jsonl"; rm -f "$f"
        "$PY" -m scripts.netv2_ledger.deep --net "$R/net.pt" --seed "$seed" --pairs "$pairs" ${rest//..\//$D/} --device cuda --out "$f" 2> "$f.err" < /dev/null && "$PY" -c "
import gzip, json, sys
a, b = ([x for x in map(json.loads, o(p, 'rt')) if x['kind'] != 'config'] for o, p in ((gzip.open, sys.argv[1]), (open, sys.argv[2])))
for x in a + b: [x.pop(k, None) for k in ('seconds', 'node', 'host')]
sys.exit(a != b or len(a) < 100)" "$M/done/$s.jsonl.gz" "$f") & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p" || { touch "$D/CHECK-FAILED"; die "without the option the games are not the same as before"; }; done; touch "$D/CHECKED"; say "without the option: both shards of MOVES the same as before, record for record"
  fi
  [ -e "$D/SMOKED" ] || rounds usual1; until [ -e "$D/SMOKED" ]; do sleep 60; main; done; [ -e "$D/LOOK1.txt" ] || rounds back1; until [ -e "$D/LOOK1.txt" ]; do sleep 60; main; done; ! grep -q "^CONTINUE" "$D/LOOK1.txt" || rounds back2; exit 0
fi

if [ ! -e "$D/PREPARED" ]; then takes  # the measured program of the held-out games with this match's files; the network and the opponents
  (cd "$S/deduce" && sha256sum -c --quiet FROZEN.sha256) || die "the program is not the measured one"
  rm -rf "$D/code.tmp"; mkdir -p "$R"/{claims,parts,done} && for f in P3 P4 G; do ln -f "$M/$f.pt" "$D/$f.pt" || die "link"; done && ln -f "$M/net.pt" "$R/net.pt" && cp -r "$BASE" "$D/code.tmp" &&
    cp "$NEW"/{deepplayer,deep_tasks,deep_score}.py "$D/code.tmp/scripts/netv2_ledger/" && cp "$NEW/time_worlds.py" "$D/code.tmp/scripts/netv2_size/" && cp "$NEW/match_score.py" "$D/code.tmp/scripts/netv2_deduce/" && mv "$D/code.tmp" "$D/code" || die "prepare"
  need "$D/P3.pt" 620146b08a5302ff; need "$D/P4.pt" 48926a2c88fe211a; need "$D/G.pt" b585f6a0914aa997; need "$R/net.pt" 7969697382c42b9d; need "$NEW/requests.json.gz" bf30587c8b6c3cc8; need "$NEW/trial3-arms.json" 10a820a15ab79aec
  ln -sfn ../code "$R/code"; cd "$D/code" || die "code"
  "$PY" scripts/netv2_ledger/deep_tasks.py deduceall 1 | grep -v -- "--deduce" > "$R/tasks-usual1.txt"; [ "$(wc -l < "$R/tasks-usual1.txt")" = 320 ] || die "the usual search's list"
  register; touch "$D/PREPARED"; say "prepared; the usual search's first 320 shards can be played"
fi
cd "$D/code" || die "code"
if [ ! -e "$D/code/scripts/netv2_ledger/DEDUCE_WORLDS" ]; then
  busy=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi"; [ -z "$busy" ] || die "the card is not idle: $busy"
  say "measures the worlds"; timeout -k 30 28800 "$PY" -m scripts.netv2_size.time_worlds time "$NEW/requests.json.gz" "$NEW/trial3-arms.json" "$R/net.pt" "$R/net.pt" "$D/worlds.json" deduce > "$D/worlds.log" 2>&1 || die "timing: $(tail -n 1 "$D/worlds.log" | cut -c1-300)"
  w=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['worlds'])" "$D/worlds.json") && [ "$w" -gt 0 ] || die "timing"
  [ "$w" -ge 60 ] || die "only $w worlds for the same time: the rules have to become faster first, no match"
  echo "$w" > "$D/w.tmp" && mv "$D/w.tmp" "$D/code/scripts/netv2_ledger/DEDUCE_WORLDS" || die "timing"; say "with the option: $w worlds"
fi
if [ ! -e "$D/REGISTERED" ]; then takes
  for t in 1 2; do "$PY" scripts/netv2_ledger/deep_tasks.py deduceall $t > "$R/tasks-all$t.txt" && tac "$R/tasks-all$t.txt" > "$R/tasks-back$t.txt" || die "lists"; done
  "$PY" -c "
import sys; sys.path.insert(0, 'scripts/netv2_ledger')
from deep_tasks import task
for f in ('P3', 'EP3', 'G', 'EG'):
    n = f'deducesmoke-{f}-0'; m, s, p, a = task(n); print(n, m, s, p, *a)" > "$R/tasks-smoke.txt" && ! grep -q unknown "$R"/tasks-*.txt && [ "$(cat "$R"/tasks-all?.txt | wc -l)" = 1600 ] && ! grep -qvxFf "$R/tasks-all1.txt" "$R/tasks-usual1.txt" || die "lists"
  register; touch "$D/REGISTERED"; say "registered: 1600 shards"
fi
if [ ! -e "$D/SMOKED" ]; then play smoke; [ "$(ls "$R/done" | grep -c '^deducesmoke-')" = 4 ] || die "smoke"; until [ -e "$D/CHECKED" ]; do [ ! -e "$D/CHECK-FAILED" ] || die "the check without the option failed"; sleep 30; done; touch "$D/SMOKED"; say "smoke: 4 of 4"; fi
scored() { [ -e "$D/$2" ] || { takes; "$PY" scripts/netv2_deduce/match_score.py "$D" "$1" > "$D/$2.tmp" 2>&1 || die "scoring: $(tail -n 1 "$D/$2.tmp")"
    head -n 1 "$D/$2.tmp" | grep -qE "^($3)" || die "no decision in $2.tmp"; until mv "$D/$2.tmp" "$D/$2"; do say "$2 not written, again"; sleep 60; done; say "$2: $(head -n 1 "$D/$2")"; }; }
[ -e "$D/LOOK1.txt" ] || { rounds all1; say "stage 1 is there"; }; scored 1 LOOK1.txt "CONTINUE$|CLOSED FOR BUDGET"
case $(head -n 1 "$D/LOOK1.txt") in CONTINUE) ;; CLOSED*) exit 0;; *) die "LOOK1.txt cannot be read";; esac
[ -e "$D/RESULT.txt" ] || { rounds all2; say "stage 2 is there"; }; scored 2 RESULT.txt "ADVANCE$|CLOSED$|UNDECIDED$"
