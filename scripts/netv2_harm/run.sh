#!/usr/bin/env bash
# run.sh DIR CHECK NEW_SHA16 SEED prepare|play|rehearse : the check for harm against Foul Play (PREREG.md). CHECK: MAIN7085, SIXTURNS or DEDUCE, a line of arms.py: which network and which search each of the two players has.
# The live player and a new one, each with its own search (live.json, new.json, made by arms.py and registered), on the same teams: two parts of 504 games an arm (252 pairs each), the second part in the other order. Program: the
# one of the 71.03 run (council/fpreplay4-20261218) with the search and the network code of the matches (deep.py, damage.py, model.py, stacked.py) for both arms. First a pilot of 24 games an arm on teams of its own, read for faults only.
# No result is printed here; score.py does that once. rehearse: after prepare, only the pilot and the check of what was played.
# Inside an allocation with 1 GPU and 24 cores that trains nothing. DIR/new holds this file, score.py, arms.py, deep.py, damage.py, model.py, stacked.py and new.pt (the new player's network); net.pt (the live one) comes from the live bot's folder.
set -uo pipefail
[ -n "${HARM_CLEAN:-}" ] || exec env -i HARM_CLEAN=1 HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 SLURM_JOB_ID="$SLURM_JOB_ID" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" bash "$0" "$@"
ulimit -Su hard
L=$(realpath "$1"); CHECK=$2 SHA=$3 SEED=$4 DO=$5; B=/vol/bitbucket/fr1226/porygon-ws-netv2; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; O=$B/council/fpreplay4-20261218
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L/STATUS"; }
fail() { say "FAILED $*"; exit 1; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || fail "$1: not the registered file"; }
# DEDUCE's search draws the sets in the host: with the host of the 71.03 run the option would be dropped without a word. These files have to be there, in DIR/new, as they were played in the match; both arms get them
SEARCH=(netv2_ledger/deepplayer.py netv2_ledger/host.js netv2_ledger/worlds.js netv2_deduce/evidence.js)
list() { bash "$L/code/scripts/netv2_ledger/fp_replay_register.sh" "$L" && (cd "$L" && sha256sum new.pt live.json new.json new/run.sh new/score.py new/arms.py); }
if [ "$DO" = prepare ]; then
  [ ! -e "$L/code" ] || fail "prepared before"
  cp -r "$O/code" "$L/code" && cp "$L/new/deep.py" "$L/code/scripts/netv2_ledger/deep.py" && cp "$L"/new/{damage,model,stacked}.py "$L/code/src/porygon/v2/" &&
    { [ "$CHECK" != DEDUCE ] || { mkdir -p "$L/code/scripts/netv2_deduce" && for f in "${SEARCH[@]}"; do cp "$L/new/${f#*/}" "$L/code/scripts/$f" || fail "$f"; done && grep -q "deduce" "$L/code/scripts/netv2_ledger/host.js"; }; } && ln "$HOME/porygon-runs/bot/P4.pt" "$L/P4.pt" && ln "$HOME/porygon-runs/bot/sight.pt" "$L/net.pt" && ln "$L/new/new.pt" "$L/new.pt" || fail "copy"
  need "$L/net.pt" 7969697382c42b9d; need "$L/code/src/porygon/v2/damage.py" 90731fff8995ae51; need "$L/P4.pt" 48926a2c88fe211a; need "$L/new.pt" "$SHA"
  "$PY" "$L/new/arms.py" write "$CHECK" "$L" "$SHA" || fail "the two players"
  list > "$L/REGISTRATION.sha256" || fail "list of files"; say "prepared, $CHECK, seed $SEED, new network $SHA"; exit
fi
registered() { list > "$L/$1.sha256" && cmp "$L/$1.sha256" "$L/REGISTRATION.sha256" || fail "files changed"; say "files as registered at the $1"; }
mkdir "$L/runs" || fail "runs exists: not played twice"
registered start; need "$L/new.pt" "$SHA"
TMPDIR=$(mktemp -d /tmp/harm.XXXX) || exit 1
export HC=$L/code TMPDIR SLURM_SUBMIT_DIR=$B
cd "$B" || exit 1
play() {  # play ARM GAMES SEED FOLDER
  local rc net=$L/net.pt; [ "$1" = live ] || net=$L/new.pt
  mkdir -p "$4"; say "${4#"$L"/}: $2 games, seed $3, on $(hostname)"
  OUTROOT=$4 bash "$HC/scripts/netv2_ledger/fp9_deep.sbatch" "$net" "$2" --gen 9 --seed "$3" --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
    --deep "$(cat "$L/$1.json")" > "$4.log" 2>&1
  rc=$?; say "${4#"$L"/}: exit $rc, $(cat "$4"/foulplay-*/battles.jsonl 2>/dev/null | wc -l) of $2 games"
  [ "$rc" = 0 ] || fail "$1: the arm is not complete, nothing more is played"
}
fit() { "$PY" "$L/new/score.py" --audit "$L/runs/$1" "$2" >> "$L/STATUS" 2>&1 || fail "$1: not fit"; }  # faults only, no result
for arm in new live; do play $arm 24 $((SEED + 1)) "$L/runs/pilot/$arm"; done; fit pilot 24
if [ "$DO" = rehearse ]; then registered end; "$PY" "$L/new/score.py" --design "$L" pilot >> "$L/STATUS" 2>&1 || fail "not what was registered"; say "REHEARSED"; exit; fi
for arm in new live; do play $arm 504 "$SEED" "$L/runs/one/$arm"; done; fit one 504
for arm in live new; do play $arm 504 $((SEED + 10)) "$L/runs/two/$arm"; done; fit two 504
registered end; say "COMPLETE"
