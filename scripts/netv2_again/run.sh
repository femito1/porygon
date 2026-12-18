#!/bin/bash
# AGAIN's full run inside an allocation that trains nothing: run.sh HASH (from PREREG.md).
set -euo pipefail
ulimit -Su hard
HASH=$1
N=$(realpath "$(dirname "$0")/../../.."); OUT=$N/main
G=/vol/bitbucket/fr1226/gloria
PY=$G/.venv/bin/python
export PORYGON_PS=$N/showdown PORYGON_NODE=$G/.node/bin/node
unset NODE_OPTIONS NODE_PATH PIKANODE PYTHONHOME PYTHONOPTIMIZE TRACE
export PYTHONPATH=$N/code:$N/code/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$N"
games=code/scripts/netv2_again/games.json
files() {
  {
    find -L code showdown -type f ! -path '*/__pycache__/*' ! -path 'code/scripts/netv2_again/PREREG.md' -print0 &&
    "$PY" -s -c 'import json,sys; print("".join("streams/" + n + "\0" for n in json.load(open(sys.argv[1]))), end="")' "$games" &&
    printf '%s\0' net.pt P4.pt "$PORYGON_NODE" "$(readlink -f "$PY")" "$G/.venv/lib/python3.12/site-packages/torch/version.py"
  } | LC_ALL=C sort -zu | xargs -0 -r sha256sum | sha256sum | cut -d' ' -f1
}
if [ "$HASH" = --hash ]; then files; exit; fi

mkdir -p "$OUT"
exec 9>"$OUT/lock"
flock -n 9
if grep -q ' COMPLETE$' "$OUT/STATUS" 2>/dev/null; then exit 0; fi
say() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/STATUS"; }
trap 'say FAILED' ERR
check() {
  local actual
  actual=$(files) || return 1
  [ "$actual" = "$HASH" ] || { say "REFUSED: files $actual, registered $HASH"; return 1; }
}
check
say "start: 1250 games, four workers, files $HASH, on $(hostname)"
one() {
  for try in 1 2 3; do
    "$PY" -s -m scripts.netv2_again.measure net.pt P4.pt streams "$OUT/$1.jsonl" "$1" 4 "$games" >> "$OUT/$1.log" 2>&1 && { say "worker $1 done"; return 0; }
    say "worker $1 ended with an error, try $try"
  done
  return 1
}
pids=()
for i in 0 1 2 3; do one "$i" & pids+=($!); done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
check
[ "$bad" = 0 ]
"$PY" -s code/scripts/netv2_again/score.py "$OUT"/{0,1,2,3}.jsonl > "$OUT/score.tmp"
mv "$OUT/score.tmp" "$OUT/score.txt"
say COMPLETE
