#!/usr/bin/env bash
# bash vf2_run.sh DIR : coordinator of VALUEFIT2 (VALUEFIT2-PREREG.md), on the GPU of the data host: data, fit, probe, match.
set -euo pipefail
ulimit -Su hard
D=$(realpath "$1"); G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python; L=scripts/netv2_ledger
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D"; sha256sum --check --quiet REGISTRATION.sha256 RUNTIME.sha256
export PYTHONPATH="$D/code/src:$D/code" OMP_NUM_THREADS=2
cd code
read -r DS DP D0 PS PP P0 MS MP M0 <<< "${VF2_SIZES:-100 100 8267000 32 20 8267100 64 80 8267200}"  # as in vf2_tasks.py
phase() {  # PHASE: open it and wait for every task
  local n; n=$(wc -l < "$D/tasks/$1.txt"); touch "$D/GO-$1"
  while :; do
    local ok=0 bad=0 t
    while read -r t _; do
      if [ -e "$D/done/$t" ]; then ok=$((ok + 1)); elif [ -e "$D/failed/$t" ]; then bad=$((bad + 1))
      elif [ -n "$(find "$D/claims/$t" -maxdepth 0 -mmin +240 2>/dev/null)" ]; then  # its worker is dead: free the claim once, then give up
        if [ -e "$D/stale/$t" ]; then touch "$D/failed/$t"; else mv "$D/claims/$t" "$D/stale/$t"; echo "freed the claim of $t" >> "$D/problems.txt"; fi
      fi
    done < "$D/tasks/$1.txt"
    echo "PLAYING $1: $ok of $n shards, $bad failed" > "$D/STATUS"
    ((ok + bad < n)) || break
    sleep 60
  done
}
phase data
"$PY" $L/check_complete.py "$D/data" dataS "$DS" "$DP" "$D0" > "$D/data-S.check"
"$PY" $L/check_complete.py "$D/data" dataR "$DS" "$DP" "$D0" > "$D/data-R.check"
echo FITTING > "$D/STATUS"
for a in S R; do
  "$PY" -m scripts.netv2_ledger.critic_fit fit --net "$D/net.pt" --dumps "$D"/data/data$a*.npz --out "$D/critic-$a" --report "$D/fit-$a.json" > "$D/fit-$a.log" 2>&1
done
# diagnostic: every critic on the search games' gate pairs (the R critics never saw search games)
"$PY" -m scripts.netv2_ledger.critic_fit score --net "$D/net.pt" --critics "$D"/critic-[SR]-*.pt --dumps "$D"/data/dataS*.npz --report "$D/gate-on-S.json" > "$D/score.log" 2>&1
phase probe
"$PY" $L/vf2_choose.py "$D" "$PS" "${VF2_MIN_FLIPS:-0.05}" > "$D/choice.json"   # the critic to play, from the select loss and the probe only
recipe=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["recipe"] or "")' "$D/choice.json")
if [ -z "$recipe" ]; then echo "STOPPED: neither search-trained critic changes enough of the search's decisions; no match" > "$D/STATUS"; exit 0; fi
cp "$D/critic-S-$recipe.pt" "$D/critic-S.pt"; cp "$D/critic-R-$recipe.pt" "$D/critic-R.pt"
phase match
export SHARDS=$MS
for arm in orig S R; do
  "$PY" $L/check_complete.py "$D/match" $arm "$MS" "$MP" "$M0" > "$D/$arm.check"
  "$PY" $L/compare.py "$D/match:$arm" > "$D/$arm.json"
done
"$PY" $L/compare.py "$D/match:S" "$D/match:orig" > "$D/S-vs-orig.json"
"$PY" $L/compare.py "$D/match:S" "$D/match:R" > "$D/S-vs-R.json"
"$PY" $L/compare.py "$D/match:R" "$D/match:orig" > "$D/R-vs-orig.json"
echo COMPLETE > "$D/STATUS"
