#!/usr/bin/env bash
# arm_eval.sh : wait for the fork's two published endpoints, then play the registered matches (eval.sh primary, then the p3 diagnostic).
# Runs as a step of an allocation that trains nothing. It never reads a score. Without endpoints (FAILED, or none by UNTIL) it plays nothing and says so in eval/ARM_STATUS.
set -euo pipefail
D=${RARE_DIR:-/vol/bitbucket/fr1226/porygon-ws-netv2/council/rare-20261218}
EVAL_SHA=${RARE_EVAL_SHA:-68f70009909837401b7a7a6e59321abacd6d8c554908cb54ba07970c0665c340}
UNTIL=$(date -u -d "${RARE_UNTIL:-2026-12-20T08:00:00Z}" +%s); POLL=${RARE_POLL:-60}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/eval/ARM_STATUS"; }
trap 'rc=$?; [ "$rc" = 0 ] || say "STOPPED ($rc)"' EXIT
say "armed on $(hostname), until $(date -u -d "@$UNTIL" +%FT%TZ)"
until [ -e "$D/ARMS_DONE" ]; do
  [ ! -e "$D/FAILED" ] || { say "the fork FAILED: no match is played"; exit 3; }
  [ "$(date -u +%s)" -lt "$UNTIL" ] || { say "no endpoints in time: no match is played"; exit 4; }
  sleep "$POLL"
done
[ "$(sha256sum "$D/eval/eval.sh" | cut -d' ' -f1)" = "$EVAL_SHA" ] || { say "eval.sh is not the committed one"; exit 5; }
for mode in primary p3; do say "$mode: start"; bash "$D/eval/eval.sh" "$mode"; say "$mode: ended"; done
