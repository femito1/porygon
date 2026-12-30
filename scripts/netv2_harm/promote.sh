#!/usr/bin/env bash
# promote.sh MAIN7085|SIXTURNS : from the last game of a match to a program that is ready for the arena, without a person (PREREG.md; Codex astra's sixth answer, docs/council/astra-20261227/DECISION-8.md). Called by follow.sh on the 24-core
# machine as soon as every shard is there. 1. the registered score, once. 2. ADVANCE: the check for harm against Foul Play, scored once. 3. ON TO THE ARENA TRIAL: the trial's own program and both players against the stand-in arena.
# 4. READY: pkmnbot/live/trial.sh on the login node puts the trial online. Every other end is written down and nothing more happens. Each step leaves a file and is never done twice; DONE: nothing is left for this script.
set -uo pipefail; ulimit -Su hard
S=${F_HOME:-/homes/fr1226/porygon-runs} PY=${F_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}; M=$S/main7085 P=$S/promote CHECK=$1
case $CHECK in MAIN7085) folder=challenger prefix="" seed=8303000;; SIXTURNS) folder=six prefix=H seed=8304000;; *) echo "which check?"; exit 2;; esac
D=$P/$CHECK; mkdir -p "$D"; exec 9> "$D/lock"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $CHECK ($(hostname -s)): $*" | tee -a "$P/STATUS"; }
end() { say "$*"; echo "$*" > "$D/DONE"; exit 0; }
broken() { say "FAILED: $*"; echo "FAILED: $*" > "$D/DONE"; exit 1; }  # a person has to look; the matches go on
once() {  # once FILE COMMAND... : what it prints, whole or not at all
  local f=$1; shift; [ -e "$f" ] && return 0; "$@" > "$f.tmp" 2> "$f.err" && [ -s "$f.tmp" ] && mv "$f.tmp" "$f"; }
[ ! -e "$D/DONE" ] || exit 0
export PYTHONPATH="$M/code2/src:$M/code2" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
once "$D/VERDICT.txt" "$PY" "$M/code2/scripts/netv2_main7085/score.py" "$M/$folder" "$M/sight" $prefix || broken "the score: $(tail -n 1 "$D/VERDICT.txt.err" | cut -c1-300)"
say "$(head -n 1 "$D/VERDICT.txt")"; [ "$(head -n 1 "$D/VERDICT.txt")" = ADVANCE ] || end "the match does not ask for more"
H=$D/harm sha=$(sha256sum "$M/$folder/net.pt" | cut -c1-16)
if [ ! -e "$H/REGISTRATION.sha256" ]; then
  [ ! -e "$H/code" ] || broken "the preparation was broken off"
  mkdir -p "$H/new" && cp "$P"/new/{run.sh,score.py,arms.py} "$M"/code2/scripts/netv2_ledger/deep.py "$M"/code2/src/porygon/v2/{damage,model,stacked}.py "$H/new/" && ln -f "$M/$folder/net.pt" "$H/new/new.pt" || broken "copy"
  bash "$H/new/run.sh" "$H" "$CHECK" "$sha" $seed prepare > /dev/null || broken "prepare: $(tail -n 1 "$H/STATUS")"
fi
if [ ! -e "$H/HARM.txt" ]; then
  if ! tail -n 1 "$H/STATUS" | grep -q "Z COMPLETE$"; then [ ! -e "$H/runs" ] || broken "the games against Foul Play were broken off"
    say "plays against Foul Play"; bash "$H/new/run.sh" "$H" "$CHECK" "$sha" $seed play > /dev/null || broken "Foul Play: $(tail -n 1 "$H/STATUS" | cut -c1-300)"; fi
  once "$H/HARM.txt" "$PY" "$H/new/score.py" "$H" || broken "the check's score: $(tail -n 1 "$H/HARM.txt.err" | cut -c1-300)"
fi
say "$(tail -n 1 "$H/HARM.txt")"; grep -q "ON TO THE ARENA TRIAL" "$H/HARM.txt" || end "stopped by the check for harm"
T=$D/trial
if [ ! -e "$T/READY" ]; then rm -rf "$T"; mkdir -p "$T"; ln "$M/$folder/net.pt" "$T/new.pt" || broken "link"
  names=$("$PY" "$P/new/arms.py" trial "$CHECK" "$S/bot" "$S/bot/new-$CHECK.pt" "$T/arms.json") || broken "the trial's arms"
  sed "s#$S/bot/new-$CHECK.pt#$T/new.pt#g" "$T/arms.json" > "$T/arms-test.json"; cp -r "$S/bot/code-best" "$T/code" && cp "$P/new/test-lanes.sh" "$T/code/scripts/pkmnbot/" || broken "copy of the arena's program"
  LANES_NET=$S/bot/sight.pt LANES_ARMS=$T/arms-test.json LANES_TRIAL="trial-4:${names/ /,}" LANES_LIMIT=5400 LANES_KEEP=$T/test bash "$T/code/scripts/pkmnbot/test-lanes.sh" rough 24 5 3 > "$T/test.txt" 2>&1
  grep -q "^COMPLETE" "$T/test.txt" || broken "the trial's program is not clean: $(tail -n 1 "$T/test.txt" | cut -c1-200)"
  rm -rf "$T/code"; echo "$CHECK ${names#live } $sha" > "$T/ready.tmp" && mv "$T/ready.tmp" "$T/READY"
fi
end "ready for the arena trial"
