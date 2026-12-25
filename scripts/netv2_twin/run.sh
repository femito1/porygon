#!/usr/bin/env bash
# run.sh prepare | checks | smoke | run WORKERS | back WORKERS : the matches of PREREG.md, inside allocations that train nothing. `run` may be started again and on several machines at once (one per machine):
# finished shards stay, and a machine only releases claims that it made itself. My files come from $D/new.
set -euo pipefail; ulimit -Su hard
C=/vol/bitbucket/fr1226/porygon-ws-netv2/council; D=$C/twin-20261224; O=$C/sightsearch-20261223; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; H=$(hostname)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/STATUS"; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || { echo "$1: not the registered file"; exit 1; }; }
case $1 in
prepare)
  [ ! -e "$D/code" ]; cp -r "$O/code" "$D/code"; cp "$D"/new/deep{,_tasks,_score}.py "$D/code/scripts/netv2_ledger/"
  cp "$O/P3.pt" "$O/P4.pt" "$O/G.pt" "$D/"; cp "$O/sight/net.pt" "$D/T.pt"; mkdir -p "$D"/run/{claims,parts,done}; cp "$O/live/net.pt" "$D/run/net.pt"
  need "$D/P3.pt" 620146b08a5302ff; need "$D/P4.pt" 48926a2c88fe211a; need "$D/G.pt" b585f6a0914aa997; need "$D/T.pt" 7969697382c42b9d; need "$D/run/net.pt" 363404a17d7a2527
  cd "$D/run"; ln -s ../code code
  (cd code && "$PY" scripts/netv2_ledger/deep_tasks.py twinall) > tasks-twinall.txt
  (cd code && "$PY" -c "
import sys; sys.path.insert(0, 'scripts/netv2_ledger')
from deep_tasks import task
for n in ('twinsmoke-P3-0', 'twinsmoke-TP3-0', 'twinsmoke-TG-0'):
    m, s, p, a = task(n); print(n, m, s, p, *a)") > tasks-twinsmoke.txt
  { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REGISTRATION.sha256; say "prepared" ;;
checks) # a finished live shard again, by the new program: plain, and with our own network as the mirror. Only how many records agree is printed; the plain one must agree in all, the other is for a person to accept before GO
  export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1
  mkdir -p "$D/checks"; cd "$D/code"; L=$O/live; pids=()
  for m in plain mirror; do for t in P3 G; do
    n=sightsearch-$t-0; f=$L/done/$n.jsonl.gz; rm -f "$D/checks/$m-$t.jsonl"
    (extra=(); [ $m = plain ] || extra=(--mirror "$L/net.pt")
     "$PY" -m scripts.netv2_ledger.deep --net "$L/net.pt" --seed $((8292000 + $([ $t = G ] && echo 500 || echo 0))) --pairs 8 --worlds 64 --depth 8 --mean --fast --foe-depth 4 --foe-net "$D/$t.pt" --first 1.0 --later 1.0 --other "$D/P4.pt" \
       "${extra[@]}" --device cuda --out "$D/checks/$m-$t.jsonl" 2> "$D/checks/$m-$t.err"
     "$PY" -c "
import gzip, json, sys
a, b = ([x for x in map(json.loads, o(p, 'rt')) if x['kind'] != 'config'] for o, p in ((gzip.open, sys.argv[1]), (open, sys.argv[2])))
for x in a + b: x.pop('seconds', None)
n = sum(x == y for x, y in zip(a, b))
g = [[(x['id'], x['score'], x['turn']) for x in r if x['kind'] == 'game'] for r in (a, b)]
print(sys.argv[3], len(a), len(b), 'records,', n, 'equal, games', 'same' if g[0] == g[1] else 'different')
sys.exit(sys.argv[3].startswith('plain') and a != b)" "$f" "$D/checks/$m-$t.jsonl" "$m $n" > "$D/checks/$m-$t.txt") & pids+=($!)
  done; done; for p in "${pids[@]}"; do wait "$p" || { say "a check failed"; exit 1; }; done; say "checks: $(cat "$D"/checks/*.txt | tr '\n' ';')" ;;
smoke) bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D/run" twinsmoke 3 0; [ ! -s "$D/run/problems.txt" ]; [ "$(find "$D/run/done" -name 'twinsmoke-*' | wc -l)" = 3 ]; say "smoke: 3 of 3" ;;
run|back)  # back: the same shards from the end of the list, for a second machine: two that walk the same way keep reaching for the same shard at once, and mkdir on this disk can give it to both
  L=twinall; [ $1 = run ] || { L=twinback; [ -e "$D/run/tasks-$L.txt" ] || { tac "$D/run/tasks-twinall.txt" > "$D/run/tasks-$L.$$" && mv "$D/run/tasks-$L.$$" "$D/run/tasks-$L.txt"; }; }
  [ -e "$D/GO" ] || { echo "no GO"; exit 1; }
  exec 9> "$D/lock-$H"; flock -n 9 || { echo "already running here"; exit 1; }
  say "start on $H, $2 workers"; trap 'say "ended on $H ($?)"' EXIT
  for c in "$D"/run/claims/*; do [ ! -d "$c" ] || [ -e "$D/run/done/${c##*/}.jsonl.gz" ] || ! grep -q "^$H " "$c/who" 2>/dev/null || rm -r "${c:?}"; done
  bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D/run" $L "$2" 0 9>&- & wait
  say "workers done on $H: $(ls "$D/run/done" | grep -c '^twin\(new\)\?-') of 2250 shards" ;;
esac
