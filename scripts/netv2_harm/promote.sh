#!/usr/bin/env bash
# promote.sh MAIN7085|SIXTURNS|DEDUCE : from the last game of a match to a program that is ready for the arena, without a person (PREREG.md; Codex astra's sixth answer, docs/council/astra-20261227/DECISION-8.md). Called by follow.sh on the 24-core
# machine as soon as every shard is there. 1. the registered score, once. 2. ADVANCE: the check for harm against Foul Play, scored once. 3. ON TO THE ARENA TRIAL: the trial's own program and both players against the stand-in arena.
# 4. READY: pkmnbot/live/trial.sh on the login node puts the trial online. Every other end is written down and nothing more happens. Each step leaves a file and is never done twice; DONE: nothing is left for this script.
# DEDUCE (netv2_deduce/MATCH-PREREG.md) has the live network and a search of its own PROGRAM: its match scores itself, and the files of promote/deduce-new (checked against the match's, and by FILES.sha256) go to Foul Play and, laid over the
# live bot's program, to the arena. trial/code is that program; trial.sh puts it in the place of the live one.
set -uo pipefail; ulimit -Su hard
S=${F_HOME:-/homes/fr1226/porygon-runs} PY=${F_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}; M=$S/main7085 P=$S/promote CHECK=$1
case $CHECK in MAIN7085) folder=challenger prefix="" seed=8303000;; SIXTURNS) folder=six prefix=H seed=8304000;; DEDUCE) seed=8309000;; *) echo "which check?"; exit 2;; esac
D=$P/$CHECK; mkdir -p "$D"; exec 9> "$D/lock"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $CHECK ($(hostname -s)): $*" | tee -a "$P/STATUS"; }
end() { say "$*"; echo "$*" > "$D/DONE"; exit 0; }
broken() { say "FAILED: $*"; echo "FAILED: $*" > "$D/DONE"; exit 1; }  # a person has to look; the matches go on
once() {  # once FILE COMMAND... : what it prints, whole or not at all
  local f=$1; shift; [ -e "$f" ] && return 0; "$@" > "$f.tmp" 2> "$f.err" && [ -s "$f.tmp" ] && mv "$f.tmp" "$f"; }
[ ! -e "$D/DONE" ] || exit 0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
if [ "$CHECK" = DEDUCE ]; then X=$S/deduce-match N=$P/deduce-new net=$S/bot/sight.pt
  if [ ! -s "$D/VERDICT.txt" ]; then r=$X/RESULT.txt; [ -s "$r" ] || { r=$X/LOOK1.txt; grep -q "^CLOSED" "$r" 2>/dev/null; } || { say "the match has no verdict yet"; exit 0; }; once "$D/VERDICT.txt" cat "$r" || broken "copy of the verdict"; fi
else net=$M/$folder/net.pt; export PYTHONPATH="$M/code2/src:$M/code2"
  once "$D/VERDICT.txt" "$PY" "$M/code2/scripts/netv2_main7085/score.py" "$M/$folder" "$M/sight" $prefix || broken "the score: $(tail -n 1 "$D/VERDICT.txt.err" | cut -c1-300)"
fi
say "$(head -n 1 "$D/VERDICT.txt")"; [ "$(head -n 1 "$D/VERDICT.txt")" = ADVANCE ] || end "the match does not ask for more"
H=$D/harm sha=$(sha256sum "$net" | cut -c1-16)
program() {  # DEDUCE: the files that were played in the match, but for evidence.js, whose cache of battles was repaired after the match had begun (MATCH-PREREG.md, changes)
  local f; (cd "$N" && sha256sum -c --quiet FILES.sha256) || broken "promote/deduce-new is not what was checked"; [ -s "$X/code/scripts/netv2_ledger/DEDUCE_WORLDS" ] || broken "no measured number of worlds"
  for f in deep.py deepplayer.py host.js worlds.js; do cmp -s "$N/$f" "$X/code/scripts/netv2_ledger/$f" || broken "$f is not the match's"; done
  for f in damage.py model.py stacked.py; do cmp -s "$N/$f" "$X/code/src/porygon/v2/$f" || broken "$f is not the match's"; done; }
if [ ! -e "$H/REGISTRATION.sha256" ]; then
  [ ! -e "$H/code" ] || broken "the preparation was broken off"
  mkdir -p "$H/new" && cp "$P"/new/{run.sh,score.py,arms.py} "$H/new/" || broken "copy"
  if [ "$CHECK" = DEDUCE ]; then program; cp "$N"/*.{py,js} "$X/code/scripts/netv2_ledger/DEDUCE_WORLDS" "$H/new/" || broken "copy"
  else cp "$M"/code2/scripts/netv2_ledger/deep.py "$M"/code2/src/porygon/v2/{damage,model,stacked}.py "$H/new/" || broken "copy"; fi; ln -f "$net" "$H/new/new.pt" || broken "copy"
  bash "$H/new/run.sh" "$H" "$CHECK" "$sha" $seed prepare > /dev/null || broken "prepare: $(tail -n 1 "$H/STATUS")"
fi
if [ ! -e "$H/HARM.txt" ]; then
  if ! tail -n 1 "$H/STATUS" | grep -q "Z COMPLETE$"; then [ ! -e "$H/runs" ] || broken "the games against Foul Play were broken off"
    say "plays against Foul Play"; bash "$H/new/run.sh" "$H" "$CHECK" "$sha" $seed play > /dev/null || broken "Foul Play: $(tail -n 1 "$H/STATUS" | cut -c1-300)"; fi
  once "$H/HARM.txt" "$PY" "$H/new/score.py" "$H" || broken "the check's score: $(tail -n 1 "$H/HARM.txt.err" | cut -c1-300)"
fi
say "$(tail -n 1 "$H/HARM.txt")"; grep -q "ON TO THE ARENA TRIAL" "$H/HARM.txt" || end "stopped by the check for harm"
T=$D/trial
parity() {  # TRIAL4-PREREG.md: the live player has to give the same choice and the same numbers in the trial's program as in the live bot's, on 40 recorded requests. PARITY names the program for which that was seen; trial.sh asks for it
  local c code; export PORYGON_PS=${PORYGON_PS:-/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11} PORYGON_NODE=${PORYGON_NODE:-/vol/bitbucket/fr1226/gloria/.node/bin/node}; : > "$T/parity.txt"
  for c in live trial; do code=$S/bot/code-best; [ $c = live ] || code=$T/code
    (cd "$code" && PYTHONPATH="$code/src:$code" "$PY" "$P/new/same_live.py" "$net" "$T/arms-test.json" live "$S/deduce-match-new/requests.json.gz" "$T/search-$c.json") >> "$T/parity.txt" 2>&1 || return 1; done
  "$PY" "$P/new/same_live.py" same "$T/search-live.json" "$T/search-trial.json" >> "$T/parity.txt" 2>&1 || return 1
  (cd "$T/code" && md5sum --quiet -c ../repo.md5) >> "$T/parity.txt" 2>&1 && sha256sum < "$T/repo.md5" | cut -c1-64 > "$T/PARITY"; }
if [ ! -e "$T/READY" ]; then rm -rf "$T"; mkdir -p "$T"; ln "$net" "$T/new.pt" || broken "link"
  names=$("$PY" "$H/new/arms.py" trial "$CHECK" "$S/bot" "$S/bot/new-$CHECK.pt" "$T/arms.json") || broken "the trial's arms"
  sed "s#$S/bot/new-$CHECK.pt#$T/new.pt#g" "$T/arms.json" > "$T/arms-test.json"; cp -r "$S/bot/code-best" "$T/code" && cp "$P/new/test-lanes.sh" "$T/code/scripts/pkmnbot/" || broken "copy of the arena's program"
  if [ "$CHECK" = DEDUCE ]; then program; mkdir -p "$T/code/scripts/netv2_deduce" && cp "$N"/{deep.py,deepplayer.py,host.js,worlds.js} "$T/code/scripts/netv2_ledger/" && cp "$N/evidence.js" "$T/code/scripts/netv2_deduce/" || broken "the search in the arena's program"; fi
  LANES_NET=$S/bot/sight.pt LANES_ARMS=$T/arms-test.json LANES_TRIAL="trial-4:${names/ /,}" LANES_LIMIT=5400 LANES_KEEP=$T/test bash "$T/code/scripts/pkmnbot/test-lanes.sh" rough 24 5 3 > "$T/test.txt" 2>&1
  grep -q "^COMPLETE" "$T/test.txt" || broken "the trial's program is not clean: $(tail -n 1 "$T/test.txt" | cut -c1-200)"
  if [ "$CHECK" = DEDUCE ]; then find "$T/code" -name __pycache__ -prune -exec rm -rf {} +; (cd "$T/code" && find . -type f | sort | xargs -d '\n' md5sum) > "$T/repo.md5" && [ -s "$T/repo.md5" ] || broken "the list of the trial's program"
    parity || broken "the live player searches otherwise in the trial's program: $(tail -n 1 "$T/parity.txt" | cut -c1-200)"
  else rm -rf "$T/code"; fi
  echo "$CHECK ${names#live } $sha" > "$T/ready.tmp" && mv "$T/ready.tmp" "$T/READY"
fi
end "ready for the arena trial"
