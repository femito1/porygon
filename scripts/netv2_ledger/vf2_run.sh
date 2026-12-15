#!/usr/bin/env bash
# bash vf2_run.sh DIR : coordinator of VALUEFIT2 (VALUEFIT2-PREREG.md), on the GPU of the data host: data, fit and gate, then the match.
set -euo pipefail
ulimit -Su hard
D=$(realpath "$1"); G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python; L=scripts/netv2_ledger
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256
export PYTHONPATH="$D/code/src:$D/code" OMP_NUM_THREADS=2
cd code
phase() {  # PHASE: open it and wait for every task
  local n; n=$(wc -l < "$D/tasks/$1.txt"); touch "$D/GO-$1"
  while :; do
    local ok=0 bad=0 t
    while read -r t _; do if [ -e "$D/done/$t" ]; then ok=$((ok + 1)); elif [ -e "$D/failed/$t" ]; then bad=$((bad + 1)); fi; done < "$D/tasks/$1.txt"
    echo "PLAYING $1: $ok of $n shards, $bad failed" > "$D/STATUS"
    ((ok + bad < n)) || break
    sleep 60
  done
}
phase data
"$PY" $L/check_complete.py "$D/data" dataS 100 100 8267000 > "$D/data-S.check"
"$PY" $L/check_complete.py "$D/data" dataR 100 100 8267000 > "$D/data-R.check"
echo FITTING > "$D/STATUS"
for a in S R; do
  "$PY" -m scripts.netv2_ledger.critic_fit fit --net "$D/net.pt" --dumps "$D"/data/data$a*.npz --out "$D/critic-$a.pt" --report "$D/fit-$a.json" > "$D/fit-$a.log" 2>&1
done
# how each critic does on the search games' gate pairs (critic R never saw them)
"$PY" -m scripts.netv2_ledger.critic_fit score --net "$D/net.pt" --critics "$D/critic-S.pt" "$D/critic-R.pt" --dumps "$D"/data/dataS*.npz --report "$D/gate-on-S.json" > "$D/score.log" 2>&1
if ! "$PY" -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["gate_passed"])' "$D/fit-S.json"; then
  echo "STOPPED at the gate: the search-trained critic does not beat the original on unseen games; no match" > "$D/STATUS"; exit 0
fi
phase match
export SHARDS=64
for arm in orig S R; do
  "$PY" $L/check_complete.py "$D/match" $arm 64 80 8267200 > "$D/$arm.check"
  "$PY" $L/compare.py "$D/match:$arm" > "$D/$arm.json"
done
"$PY" $L/compare.py "$D/match:S" "$D/match:orig" > "$D/S-vs-orig.json"
"$PY" $L/compare.py "$D/match:S" "$D/match:R" > "$D/S-vs-R.json"
"$PY" $L/compare.py "$D/match:R" "$D/match:orig" > "$D/R-vs-orig.json"
echo COMPLETE > "$D/STATUS"
