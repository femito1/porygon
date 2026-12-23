#!/usr/bin/env bash
# search_run.sh prepare | checks | smoke | run [WORKERS_PER_ARM] : the matches of SEARCH-PREREG.md, inside allocations that train nothing. `run` may be started again and on several machines
# at once (one per machine): finished shards stay, and a machine only releases claims that it made itself.
set -euo pipefail; ulimit -Su hard
R=/vol/bitbucket/fr1226/porygon-ws-netv2/council; D=$R/sightsearch-20261223; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; ARMS="sight blind live"; H=$(hostname)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/STATUS"; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || { echo "$1: not the registered file"; exit 1; }; }
case $1 in
prepare) # the live bot's program as RARE's search test played it, plus: the exact blind view (deep.py), the new task table and its check. My own files come from $D/new
  [ ! -e "$D/code" ]; cp -r "$R/raresearch-20261221/code" "$D/code"; cp "$D"/new/deep{,_tasks,_score}.py "$D/code/scripts/netv2_ledger/"
  cp "$R/raresearch-20261221/P3.pt" "$R/raresearch-20261221/P4.pt" "$D/"; cp "$R/sight-20261220/g9p4.pt" "$D/G.pt"
  need "$D/P3.pt" 620146b08a5302ff; need "$D/P4.pt" 48926a2c88fe211a; need "$D/G.pt" b585f6a0914aa997
  mkdir "$D"/{sight,blind,live}
  cp "$R/sight-20261220/sight-cd.pt" "$D/sight/net.pt"; need "$D/sight/net.pt" 7969697382c42b9d
  cp "$R/sight-20261220/blind-cd.pt" "$D/blind/net.pt"; need "$D/blind/net.pt" ec449be5143e27a0
  cp "$R/raresearch-20261221/live/net.pt" "$D/live/net.pt"; need "$D/live/net.pt" 363404a17d7a2527
  for a in $ARMS; do
    cd "$D/$a"; ln -s ../code code; mkdir claims parts done
    for p in sightsearch sightsmoke; do (cd code && "$PY" scripts/netv2_ledger/deep_tasks.py $p) > "tasks-$p.txt"; done
    { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REGISTRATION.sha256
  done; say "prepared" ;;
checks) # search_check.py on seeds 8299000-8299003, four pairs each: blind behind both interfaces, and sight
  export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1
  O=$D/checks; mkdir "$O"; cd "$D/code"
  for s in 8299000 8299001 8299002 8299003; do for m in blind-plain blind-forced sight-plain; do
    "$PY" "$D/new/search_check.py" "${m#*-}" "$O/$m-$s.jsonl" "$D/${m%-*}/net.pt" "$D/G.pt" "$D/P4.pt" 4 64 $s > "$O/$m-$s.txt" 2>&1 &
  done; done; wait; say "checks ended" ;;
smoke) for a in $ARMS; do bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D/$a" sightsmoke 1 0 & done; wait; ls "$D"/*/done; cat "$D"/*/problems.txt 2>/dev/null || true ;;
run)
  exec 9> "$D/lock-$H"; flock -n 9 || { echo "already running here"; exit 1; }
  W=${2:-5}; say "start on $H, $W workers an arm"; trap 'say "ended on $H ($?)"' EXIT
  for a in $ARMS; do
    for c in "$D/$a"/claims/*; do [ ! -d "$c" ] || [ -e "$D/$a/done/${c##*/}.jsonl.gz" ] || ! grep -q "^$H " "$c/who" 2>/dev/null || rm -r "${c:?}"; done
    bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D/$a" sightsearch "$W" 0 9>&- &
  done; wait
  n=$(ls "$D"/{sight,blind,live}/done/sightsearch-* 2>/dev/null | wc -l); say "workers done on $H: $n of 2250 shards" ;;
esac
