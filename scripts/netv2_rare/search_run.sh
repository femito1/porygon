#!/usr/bin/env bash
# search_run.sh prepare | smoke | run [WORKERS_PER_ARM] : the matches of SEARCH-PREREG.md, inside an allocation that trains nothing. `run` may be started again: finished shards stay. One `run` at a time.
set -euo pipefail; ulimit -Su hard
R=/vol/bitbucket/fr1226/porygon-ws-netv2/council; D=$R/raresearch-20261221; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; ARMS="rare blind live"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/STATUS"; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || { echo "$1: not the registered file"; exit 1; }; }
case $1 in
prepare) # the live bot's program (council/fpreplay4-20261218) plus the new task table and its check; my own files come from $D/new
  for f in deep_tasks.py deep_score.py; do [ -s "$D/new/$f" ]; done
  cp -r "$R/fpreplay4-20261218/code" "$D/code"; cp "$D"/new/deep_{tasks,score}.py "$D/code/scripts/netv2_ledger/"
  cp "$R/persona-20261216/P3.pt" "$R/third-20261220/nets/J.pt" "$R/third-20261220/nets/P4.pt" "$D/"
  need "$D/P3.pt" 620146b08a5302ff; need "$D/P4.pt" 48926a2c88fe211a
  mkdir "$D"/{rare,blind,live}
  cp "$R/rare-20261218/arms/rare/final.pt" "$D/rare/net.pt"; need "$D/rare/net.pt" 00adba5e66902003
  cp "$R/../runs/r1/20261217-091316-1584278/G9q/checkpoints/ckpt_05450042276.pt" "$D/blind/net.pt"; need "$D/blind/net.pt" c77985ba1078bfd6
  cp "$R/third-20261220/nets/S.pt" "$D/live/net.pt"; need "$D/live/net.pt" 363404a17d7a2527
  for a in $ARMS; do
    cd "$D/$a"; ln -s ../code code; mkdir claims parts done
    for p in raresearch raresmoke; do (cd code && "$PY" scripts/netv2_ledger/deep_tasks.py $p) > "tasks-$p.txt"; done
    { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REGISTRATION.sha256
  done; say "prepared" ;;
smoke) for a in $ARMS; do bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D/$a" raresmoke 1 0; done; ls "$D"/*/done; cat "$D"/*/problems.txt 2>/dev/null || true ;;
run)
  exec 9> "$D/lock"; flock -n 9 || { echo "already running"; exit 1; }
  W=${2:-5}; say "start on $(hostname), $W workers an arm"; trap 'say "ended ($?)"' EXIT
  for a in $ARMS; do # a claim of a dead run is released; a finished shard keeps its claim
    for c in "$D/$a"/claims/*; do [ ! -d "$c" ] || [ -e "$D/$a/done/${c##*/}.jsonl.gz" ] || rm -r "${c:?}"; done
    bash "$D/code/scripts/netv2_ledger/deep_worker.sh" "$D/$a" raresearch "$W" 0 9>&- &
  done; wait
  n=$(ls "$D"/{rare,blind,live}/done/raresearch-* 2>/dev/null | wc -l); say "workers done: $n of 1500 shards" ;;
esac
