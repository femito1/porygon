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
phase() {  # PHASE: open it, wait for every task, and freeze the list of committed shards as PHASE-ok/, the only place they are read from
  local n last=-1 since=$SECONDS t; n=$(wc -l < "$D/tasks/$1.txt")
  [ -e "$D/$1-ok" ] && return
  touch "$D/GO-$1"
  while :; do
    local ok=0 bad=0
    while read -r t _; do
      if [ -d "$D/$1/$t" ]; then ok=$((ok + 1)); elif [ -e "$D/failed/$t" ]; then bad=$((bad + 1))
      elif [ -n "$(find "$D/claims/$t" -maxdepth 0 -mmin +240 2>/dev/null)" ]; then  # its worker is dead: free the claim once, then give up
        if [ -e "$D/stale/$t" ]; then touch "$D/failed/$t"; else mv "$D/claims/$t" "$D/stale/$t"; echo "freed the claim of $t" >> "$D/problems.txt"; fi
      fi
    done < "$D/tasks/$1.txt"
    echo "PLAYING $1: $ok of $n shards, $bad failed" > "$D/STATUS"
    ((ok + bad < n)) || break
    if ((ok + bad != last)); then last=$((ok + bad)); since=$SECONDS; fi
    if ((SECONDS - since > 28800)) || { ((SECONDS > 1800)) && [ -z "$(find "$D/alive" -type f -mmin -30)" ]; }; then
      echo "FAILED: $1 stalled at $ok of $n shards: no progress for 8 hours, or no live worker for 30 minutes" | tee "$D/STATUS" >> "$D/problems.txt"; trap - EXIT; exit 3
    fi
    sleep 60
  done
  # built aside and renamed: the list is complete or absent, also after a restart; a shard committed later is not in it and is never read
  local list; list=$(mktemp -d "$D/parts/list.XXXXXX")
  while read -r t _; do if [ -d "$D/$1/$t" ]; then ln -s "$D/$1/$t/"* "$list/"; fi; done < "$D/tasks/$1.txt"
  (cd "$list" && sha256sum *) > "$D/$1-ok.sha256"
  mv -T "$list" "$D/$1-ok"
}
phase data
"$PY" $L/check_complete.py "$D/data-ok" dataS "$DS" "$DP" "$D0" > "$D/data-S.check"
"$PY" $L/check_complete.py "$D/data-ok" dataR "$DS" "$DP" "$D0" > "$D/data-R.check"
echo FITTING > "$D/STATUS"
# after a restart nothing is fitted or chosen again: shards already played must keep their critics. Each step's report is renamed into place last.
for a in S R; do
  if [ ! -d "$D/fit-$a" ]; then
    f=$(mktemp -d "$D/parts/fit-$a.XXXXXX")  # critics, log and report appear together by one rename, which fails if a fit is already there
    "$PY" -m scripts.netv2_ledger.critic_fit fit --net "$D/net.pt" --dumps "$D"/data-ok/data$a*.npz --out "$f/critic-$a" --report "$f/fit.json" > "$f/fit.log" 2>&1
    mv -T "$f" "$D/fit-$a"
  fi
  ln -sfn "fit-$a/fit.json" "$D/fit-$a.json"
  for r in head full; do ln -sfn "fit-$a/critic-$a-$r.pt" "$D/critic-$a-$r.pt"; done
done
# diagnostic: every critic on the search games' gate pairs (the R critics never saw search games)
"$PY" -m scripts.netv2_ledger.critic_fit score --net "$D/net.pt" --critics "$D"/critic-[SR]-*.pt --dumps "$D"/data-ok/dataS*.npz --report "$D/gate-on-S.json" > "$D/score.log" 2>&1
phase probe
[ -e "$D/choice.json" ] || { "$PY" $L/vf2_choose.py "$D" "$PS" "${VF2_MIN_FLIPS:-0.05}" > "$D/.choice.json"; mv "$D/.choice.json" "$D/choice.json"; }   # the critic to play, from the select loss and the probe only
recipe=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["recipe"] or "")' "$D/choice.json")
if [ -z "$recipe" ]; then echo "STOPPED: neither search-trained critic changes enough of the search's decisions; no match" > "$D/STATUS"; exit 0; fi
for a in S R; do
  [ -e "$D/critic-$a.pt" ] || { cp "$D/critic-$a-$recipe.pt" "$D/.critic-$a.pt"; mv "$D/.critic-$a.pt" "$D/critic-$a.pt"; }
done
[ -e "$D/CRITICS.sha256" ] || { sha256sum "$D"/critic-*.pt > "$D/.critics"; mv "$D/.critics" "$D/CRITICS.sha256"; }
sha256sum --check --quiet "$D/CRITICS.sha256"
phase match
export SHARDS=$MS
for arm in orig S R; do
  "$PY" $L/check_complete.py "$D/match-ok" $arm "$MS" "$MP" "$M0" > "$D/$arm.check"
  "$PY" $L/compare.py "$D/match-ok:$arm" > "$D/$arm.json"
done
"$PY" $L/vf2_decide.py "$D/match-ok" "$MS" "$MP" > "$D/.decision"
mv "$D/.decision" "$D/DECISION.json"
echo COMPLETE > "$D/STATUS"
