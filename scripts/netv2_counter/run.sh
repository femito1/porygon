#!/usr/bin/env bash
# run.sh all WORKERS | help WORKERS : the test of PREREG.md inside an allocation that trains nothing. all: prepare -> check that nothing changes with the option off -> worlds for equal thinking time -> smoke -> stage 1
# -> the look (LOOK1.txt) -> stage 2 -> scored once -> RESULT.txt. help: a second machine, which only plays, from the end of each list. May be started again: finished steps and shards stay. NET: TRIAL 3's winner. The driver's habits (full disk, claims) are those of
# netv2_size/final.sh.
set -uo pipefail; ulimit -Su hard
C=/vol/bitbucket/fr1226/porygon-ws-netv2/council; D=${COUNTER_DIR:-/homes/fr1226/porygon-runs/counter}; NEW=/homes/fr1226/porygon-runs/counter-new; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; H=$(hostname); ME=$1 N=${2:-12}; R=$D/run
mkdir -p "$D" || exit 1; exec 9> "$D/lock-$ME$([ "$ME" = all ] || echo "-$H")"; flock -n 9 || { echo "already runs"; exit 1; }  # one "all" on all machines
say() { echo "$(date -u +%FT%TZ) counter $ME ($H): $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
(while kill -0 $$ 2>/dev/null; do touch "$D/beat-$ME-$H"; sleep 60; done) 9>&- &  # a sign of life: the claims of a machine without one for 20 minutes are free again
lives() { [ -n "$(find "$D" -maxdepth 1 -name "beat-$1" -mmin -"${2:-20}")" ]; }  # lives NAME [MINUTES]
main() { lives "all-*" 360 || die "the main driver gave no sign of life for six hours"; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || die "$1: not the registered file"; }
have() { local n=0 x; while read -r x _; do [ ! -e "$R/done/$x.jsonl.gz" ] || n=$((n + 1)); done < "$R/tasks-$1.txt"; echo $n; }
takes() { local t="$D/.space-$H" n=0; until head -c 200M /dev/zero > "$t" 2>/dev/null && [ "$(stat -c %s "$t" 2>/dev/null)" = 209715200 ]; do rm -f "$t"; n=$((n + 1)); [ $((n % 12)) != 1 ] || say "the shared disk is full: waiting"; sleep 300; done; rm -f "$t"; }
play() { local c w; for c in "$R"/claims/*; do [ -d "$c" ] && [ ! -e "$R/done/${c##*/}.jsonl.gz" ] || continue
    w=$(cut -d' ' -f1 "$c/who" 2>/dev/null); [ "$w" = "$H" ] || { [ -n "$w" ] && ! lives "*-$w"; } || [ -n "$(find "$c" -maxdepth 0 -mmin +240)" ] || continue  # its own of an earlier round, a dead machine's, or too old
    rm -r "${c:?}"; done
  bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$R" "$1" "$N" 0 9>&- & wait $!; }
rounds() { local last=-1 still=0 now all; all=$(wc -l < "$R/tasks-$1.txt"); [ "$all" -gt 0 ] || die "list $1"
  while now=$(have "$1"); [ "$now" -lt "$all" ]; do takes; play "$1"; now=$(have "$1"); [ "$now" -lt "$all" ] || break; [ "$now" = "$last" ] && still=$((still + 1)) || { still=0; last=$now; }; [ $still -lt 60 ] || die "nothing new in $still rounds: $now of $all"; sleep 300; done; }
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1
if [ "$ME" = help ]; then until [ -e "$D/SMOKED" ]; do sleep 60; main; done; [ -e "$D/LOOK1.txt" ] || rounds back1; until [ -e "$D/LOOK1.txt" ]; do sleep 60; main; done; ! grep -q "^CONTINUE" "$D/LOOK1.txt" || rounds back2; exit 0; fi

if [ ! -e "$D/PREPARED" ]; then takes  # the program of netv2_twin with this test's files; the network and the opponents
  rm -rf "$D/code.tmp"; mkdir -p "$R"/{claims,parts,done} && cp "$C/twin-20261224"/{P3,P4,G}.pt "$D/" && cp "$NEW/net.pt" "$R/net.pt" && cp -r "$C/twin-20261224/code" "$D/code.tmp" &&
    cp "$NEW"/{deep,deepplayer,deep_tasks,deep_score}.py "$NEW/deep_worker.sh" "$D/code.tmp/scripts/netv2_ledger/" && mkdir -p "$D/code.tmp/scripts/netv2_size" "$D/code.tmp/scripts/netv2_counter" &&
    cp "$NEW/time_worlds.py" "$D/code.tmp/scripts/netv2_size/" && cp "$NEW/score.py" "$D/code.tmp/scripts/netv2_counter/" && mv "$D/code.tmp" "$D/code" || die "prepare"
  need "$D/P3.pt" 620146b08a5302ff; need "$D/P4.pt" 48926a2c88fe211a; need "$D/G.pt" b585f6a0914aa997; need "$R/net.pt" "$(cut -d' ' -f1 "$NEW/WINNER")"; need "$NEW/requests.json.gz" bf30587c8b6c3cc8; need "$NEW/trial3-arms.json" 10a820a15ab79aec
  touch "$D/PREPARED"; say "prepared, network $(cat "$NEW/WINNER")"
fi
cd "$D/code" || die "code"
if [ ! -e "$D/CHECKED" ]; then  # finished shards of SIGHT's test again with the new program and the option off: every record but the settings has to be the same. The shards are those of the network that is tested
  mkdir -p "$D/checks"; O= pids=(); for x in "$C"/sightsearch-20261223/*/; do [ ! -e "$x/net.pt" ] || ! cmp -s "$x/net.pt" "$R/net.pt" || O=${x%/}; done; [ -n "$O" ] || die "no finished shards of this network"
  for t in P3 G; do (f="$D/checks/$t.jsonl"; rm -f "$f"; "$PY" -m scripts.netv2_ledger.deep --net "$R/net.pt" --seed $((8292000 + $([ $t = G ] && echo 500 || echo 0))) --pairs 8 --worlds 64 --depth 8 --mean --fast --foe-depth 4 \
      --foe-net "$D/$t.pt" --first 1.0 --later 1.0 --other "$D/P4.pt" --device cuda --out "$f" 2> "$f.err" && "$PY" -c "
import gzip, json, sys
a, b = ([x for x in map(json.loads, o(p, 'rt')) if x['kind'] != 'config'] for o, p in ((gzip.open, sys.argv[1]), (open, sys.argv[2])))
for x in a + b: x.pop('seconds', None)
sys.exit(a != b or len(a) < 100)" "$O/done/sightsearch-$t-0.jsonl.gz" "$f") & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || die "with the option off the games are not the same as before"; done; touch "$D/CHECKED"; say "option off: both shards of ${O##*/} the same as before, record for record"
fi
if [ ! -e "$D/code/scripts/netv2_ledger/COUNTER_WORLDS" ]; then
  busy=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi"; [ -z "$busy" ] || die "the card is not idle: $busy"
  say "measures the worlds"; timeout -k 30 28800 "$PY" -m scripts.netv2_size.time_worlds time "$NEW/requests.json.gz" "$NEW/trial3-arms.json" "$R/net.pt" "$R/net.pt" "$D/worlds.json" counter > "$D/worlds.log" 2>&1 || die "timing: $(tail -n 1 "$D/worlds.log" | cut -c1-300)"
  "$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['worlds'])" "$D/worlds.json" > "$D/w.tmp" && mv "$D/w.tmp" "$D/code/scripts/netv2_ledger/COUNTER_WORLDS" || die "timing"
  say "with the option: $(cat "$D/code/scripts/netv2_ledger/COUNTER_WORLDS") worlds"
fi
if [ ! -e "$R/REGISTRATION.sha256" ]; then takes; ln -sfn ../code "$R/code"
  for t in 1 2; do "$PY" scripts/netv2_ledger/deep_tasks.py counterall $t > "$R/tasks-all$t.txt" && tac "$R/tasks-all$t.txt" > "$R/tasks-back$t.txt" || die "lists"; done
  "$PY" -c "
import sys; sys.path.insert(0, 'scripts/netv2_ledger')
from deep_tasks import task
for f in ('P3', 'CP3', 'G', 'CG'):
    n = f'countersmoke-{f}-0'; m, s, p, a = task(n); print(n, m, s, p, *a)" > "$R/tasks-smoke.txt" && ! grep -q unknown "$R"/tasks-*.txt || die "lists"
  (cd "$R" && { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "registration"; say "registered: $(cat "$R"/tasks-all?.txt | wc -l) shards"
fi
[ -e "$D/SMOKED" ] || { play smoke; [ "$(ls "$R/done" | grep -c '^countersmoke-')" = 4 ] || die "smoke"; touch "$D/SMOKED"; say "smoke: 4 of 4"; }
scored() { [ -e "$D/$2" ] || { takes; "$PY" scripts/netv2_counter/score.py "$D" "$1" > "$D/$2.tmp" 2>&1 || die "scoring: $(tail -n 1 "$D/$2.tmp")"
    head -n 1 "$D/$2.tmp" | grep -qE "^($3)" || die "no decision in $2.tmp"; until mv "$D/$2.tmp" "$D/$2"; do say "$2 not written, again"; sleep 60; done; say "$2: $(head -n 1 "$D/$2")"; }; }
[ -e "$D/LOOK1.txt" ] || { rounds all1; say "stage 1 is there"; }; scored 1 LOOK1.txt "CONTINUE$|CLOSED FOR BUDGET"
case $(head -n 1 "$D/LOOK1.txt") in CONTINUE) ;; CLOSED*) exit 0;; *) die "LOOK1.txt cannot be read";; esac
[ -e "$D/RESULT.txt" ] || { rounds all2; say "stage 2 is there"; }; scored 2 RESULT.txt "ADVANCE$|CLOSED$|UNDECIDED$"
