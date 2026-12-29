#!/usr/bin/env bash
# final.sh small|big|help WORKERS_SMALL WORKERS_BIG : the final matches with the search (PREREG.md), without a person: one copy in each of two jobs (final.sbatch). Waits for both trained networks; big's machine first measures on its idle card how
# many worlds the big network gets (time_worlds.py), small's starts to play at once; each plays its own arm's list and then the other's from the end; the last one scores once -> size-final/RESULT.txt in the home folder, which has room when the shared disk is full.
# help: a third machine, which only plays. May be started again: finished shards stay, and a machine only releases claims that it made itself. FINAL_* are for the test with early networks: FINAL_SMALL, FINAL_BIG (networks), FINAL_DIR, FINAL_LIST (first lines of each list).
set -uo pipefail; ulimit -Su hard
C=/vol/bitbucket/fr1226/porygon-ws-netv2/council; D=$C/size-20261224; REAL=/homes/fr1226/porygon-runs/size-final END=/homes/fr1226/porygon-runs/size-end F=${FINAL_DIR:-$REAL}; NEW=/homes/fr1226/porygon-runs/size-new; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; H=$(hostname)
ME=$1; declare -A N=([small]=${2:-15} [big]=${3:-10}); OTHER=$([ "$ME" = big ] && echo small || echo big); LIST=${FINAL_LIST:-1500}
if [ -n "${FINAL_SMALL:-}${FINAL_BIG:-}${FINAL_LIST:-}" ]; then  # a test must never leave anything where the real one looks
  [ -n "${FINAL_SMALL:-}" ] && [ -n "${FINAL_BIG:-}" ] && [ "$LIST" -lt 1500 ] && [ "$(realpath -m "$F")" != "$REAL" ] || { echo "a test needs FINAL_SMALL, FINAL_BIG, FINAL_LIST below 1500 and its own FINAL_DIR"; exit 1; }
fi
mkdir -p "$F" || exit 1; exec 9> "$F/lock-$ME"; flock -n 9 || { echo "already runs"; exit 1; }; rm -f "$F/FAILED-$ME"
say() { echo "$(date -u +%FT%TZ) final $ME ($H): $*" | tee -a "$F/STATUS"; }
die() { say "STOPPED: $*"; echo "$*" > "$F/FAILED-$ME"; exit 1; }  # the other machine sees it; a new start of this one takes it away
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || die "$1: not the registered file"; }
have() { ls "$F/$1/done" 2>/dev/null | grep -c "^size\(new\)\?-"; }
export PYTHONPATH="$F/code/src:$F/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

from() { if [ -e "$END/small/DONE" ] && [ -e "$END/big/DONE" ]; then echo "$END/view/$1"; else echo "$D/$1"; fi; }  # both trained to the end on the home disk (home_end.sh), or, as first planned, on the shared one
takes() {  # until the shared disk takes 200 MB: it was full for five hours on 2026-12-27
  local t="$F/.space-$ME" n=0; until head -c 200M /dev/zero > "$t" 2>/dev/null && [ "$(stat -c %s "$t" 2>/dev/null)" = 209715200 ]; do rm -f "$t"; n=$((n + 1)); [ $((n % 12)) != 1 ] || say "the shared disk is full: waiting"; sleep 300; done; rm -f "$t"; }
prepare() {  # the code of netv2_twin with the new lists, the opponents, and both trained networks
  local a; rm -rf "$F/code.tmp"
  for a in small big; do mkdir -p "$F/$a"/{claims,parts,done}; done
  cp "${FINAL_SMALL:-$(from small)/cd/final.pt}" "$F/small/net.pt" && cp "${FINAL_BIG:-$(from big)/cd/final.pt}" "$F/big/net.pt" || return 1
  cp "$C/twin-20261224"/{P3,P4,G}.pt "$F/"; need "$F/P3.pt" 620146b08a5302ff; need "$F/P4.pt" 48926a2c88fe211a; need "$F/G.pt" b585f6a0914aa997; need "$NEW/requests.json.gz" bf30587c8b6c3cc8; need "$NEW/trial3-arms.json" 10a820a15ab79aec
  cp -r "$C/twin-20261224/code" "$F/code.tmp" && cp "$NEW"/deep_{tasks,score}.py "$NEW/deep_worker.sh" "$F/code.tmp/scripts/netv2_ledger/" && mkdir -p "$F/code.tmp/scripts/netv2_size" && cp "$NEW"/{time_worlds,final_score}.py "$F/code.tmp/scripts/netv2_size/" &&
    cp "$NEW/trial3-arms.json" "$NEW/requests.json.gz" "$F/" && mv "$F/code.tmp" "$F/code" || return 1
  if [ -n "${FINAL_SMALL:-}" ]; then echo "EQUAL TIME (a test)" > "$F/equal.txt"; else PYTHONPATH="$D/code" "$PY" "$D/code/scripts/netv2_size/rate.py" "$(dirname "$(from small)")" end > "$F/equal.txt" || return 1; fi
  echo "$(sha256sum < "$F/small/net.pt" | cut -c1-16) $(sha256sum < "$F/big/net.pt" | cut -c1-16)" > "$F/NETS"; touch "$F/PREPARED"; }
register() {  # register small|big : its lists, and what may not change any more
  local x=$1; ln -sfn ../code "$F/$x/code"
  (cd "$F/code" && "$PY" scripts/netv2_ledger/deep_tasks.py sizeall "$x") | { [ "$LIST" = 1500 ] && cat || awk -v n="$LIST" 'NR <= n'; } > "$F/$x/tasks-own.txt"; tac "$F/$x/tasks-own.txt" > "$F/$x/tasks-back.txt"
  { tail -n +$((LIST / 2 + 1)) "$F/$x/tasks-own.txt"; head -n $((LIST / 2)) "$F/$x/tasks-own.txt"; } > "$F/$x/tasks-mid.txt"
  (cd "$F/code" && "$PY" -c "
import sys; sys.path.insert(0, 'scripts/netv2_ledger')
from deep_tasks import task
for f in ('P3', 'G'):
    n = f'sizesmoke-{\"B\" * (sys.argv[1] == \"big\")}{f}-0'; m, s, p, a = task(n); print(n, m, s, p, *a)" "$x") > "$F/$x/tasks-smoke.txt"
  [ "$(wc -l < "$F/$x/tasks-own.txt")" = "$LIST" ] && [ "$(wc -l < "$F/$x/tasks-smoke.txt")" = 2 ] && ! grep -q unknown "$F/$x"/tasks-*.txt || die "lists of $x"
  (cd "$F/$x" && { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "registration of $x"; }
play() {  # play small|big LIST
  local c; for c in "$F/$1"/claims/*; do [ ! -d "$c" ] || [ -e "$F/$1/done/${c##*/}.jsonl.gz" ] || { ! grep -q "^$H " "$c/who" 2>/dev/null && [ -z "$(find "$c" -maxdepth 0 -mmin +240)" ]; } || rm -r "${c:?}"; done  # its own of an earlier start, or a dead machine's: a shard takes half an hour
  bash "$F/code/scripts/netv2_ledger/deep_worker.sh" "$F/$1" "$2" "${N[$1]}" 0 9>&- & wait $!; }
smoke() { [ -e "$F/$ME/SMOKED" ] || { play "$ME" smoke; [ "$(ls "$F/$ME/done" | grep -c '^sizesmoke-')" = 2 ] || die "smoke"; touch "$F/$ME/SMOKED"; say "smoke: 2 of 2"; }; }

say "waits for both networks"
until [ -n "${FINAL_SMALL:-}" ] || { [ -e "$(from small)/DONE" ] && [ -e "$(from big)/DONE" ]; }; do [ ! -e "$D/STOP" ] || { say "STOP: no final"; exit 0; }; sleep 60; done
if [ "$ME" = help ]; then
  while [ $(( $(have small) + $(have big) )) -lt $((2 * LIST)) ]; do
    [ ! -e "$F/FAILED-small" ] || [ ! -e "$F/FAILED-big" ] || exit 1
    for x in small big; do [ ! -e "$F/$x/SMOKED" ] || { cd "$F/code" && play "$x" mid; }; done; sleep ${FINAL_WAIT:-600}
  done; exit 0
fi
exec 8> "$F/lock-prepare"; flock 8; [ -e "$F/PREPARED" ] || { takes; prepare || { takes; sleep 60; prepare; } || die "prepare"; say "prepared: $(cat "$F/NETS"), $(cat "$F/equal.txt")"; }; exec 8>&-
cd "$F/code" || die "code"
if [ "$ME" = big ] && [ ! -e "$F/code/scripts/netv2_ledger/SIZE_WORLDS" ] && [ ! -e "$F/big/REGISTRATION.sha256" ]; then
  busy=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi"; [ -z "$busy" ] || [ -n "${FINAL_SMALL:-}" ] || die "the card is not idle: $busy"
  say "measures the worlds"; timeout -k 30 28800 "$PY" -m scripts.netv2_size.time_worlds time "$F/requests.json.gz" "$F/trial3-arms.json" "$F/small/net.pt" "$F/big/net.pt" "$F/worlds.json" > "$F/worlds.log" 2>&1 || die "timing: $(tail -n 1 "$F/worlds.log" | cut -c1-300)"
  "$PY" -c "import json, sys; d = json.load(open(sys.argv[1])); assert d['failures'] <= 6, d['failed']; print(d['worlds'])" "$F/worlds.json" > "$F/w.tmp" || die "timing: failed searches"
  mv "$F/w.tmp" "$F/code/scripts/netv2_ledger/SIZE_WORLDS"; say "big gets $(cat "$F/code/scripts/netv2_ledger/SIZE_WORLDS") worlds"
fi
takes; [ -e "$F/$ME/REGISTRATION.sha256" ] || { register "$ME"; say "registered"; }
smoke
last=-1 still=0
while :; do
  takes; play "$ME" own; [ ! -e "$F/$OTHER/SMOKED" ] || play "$OTHER" back
  now=$(( $(have small) + $(have big) )); [ $now -lt $((2 * LIST)) ] || break
  if [ $now = $last ]; then still=$((still + 1)); else still=0 last=$now; fi
  [ ! -e "$F/FAILED-$OTHER" ] || [ -e "$F/$OTHER/SMOKED" ] || [ "$(have "$ME")" -lt "$LIST" ] || die "own list done, the other machine stopped: $(cat "$F/FAILED-$OTHER")"
  [ $still -lt 30 ] || die "nothing new in $still rounds: $(have small) and $(have big) of $LIST"
  sleep ${FINAL_WAIT:-600}
done
say "all shards there"; [ "$LIST" = 1500 ] || { say "a test: not scored"; exit 0; }
exec 8> "$F/lock-score"; flock 8; [ -e "$F/RESULT.txt" ] && exit 0
takes; "$PY" scripts/netv2_size/final_score.py "$F" "$C/twin-20261224" "$C/sightsearch-20261223" > "$F/result.tmp" 2>&1 || die "scoring: $(tail -n 1 "$F/result.tmp")"
until mv "$F/result.tmp" "$F/RESULT.txt"; do say "RESULT.txt not written, again"; sleep 60; done; say "scored once"
