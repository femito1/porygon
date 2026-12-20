#!/usr/bin/env bash
# arm_eval.sh : after the rare-move matches on this machine, play the calibration and the diagnostic; when SIGHT's +64M network is published, play look 1 first.
# A step of an allocation that trains nothing. It reads no score.
set -uo pipefail
W=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$W/council/sight-20261220; R=$W/council/rare-20261218/eval/ARM_STATUS
say() { echo "$(date -u +%FT%TZ) arm: $*" | tee -a "$D/eval/STATUS"; }
mkdir -p "$D/eval"; say "armed on $(hostname)"
until grep -qE 'p3: ended|STOPPED' "$R"; do sleep 60; done
for c in calib hidden; do
  [ ! -e "$D/sight-064.pt" ] || [ -e "$D/eval/look1/RESULT.txt" ] || bash "$D/eval.sh" look1
  [ -e "$D/eval/$c/RESULT.txt" ] || bash "$D/eval.sh" "$c"
done
until [ -e "$D/sight-064.pt" ]; do { [ ! -e "$D/FAILED" ] && [ ! -e "$D/STOP" ]; } || { say "the training ended: no look 1"; exit 3; }; sleep 60; done
[ -e "$D/eval/look1/RESULT.txt" ] || bash "$D/eval.sh" look1; say "done"
