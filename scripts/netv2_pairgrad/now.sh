#!/usr/bin/env bash
# now.sh SESSION COMMAND... : COMMAND in the place of what a job of ours runs on this machine: every process of that session (the job's own script and what it started) is stopped, not ended, and goes on where it was when COMMAND ends, whatever way it ends; a second watch does the same after three and a half hours, or if this script is gone. NOW_BEAT: a file touched every minute meanwhile, so that other machines leave the stopped games to this one (play.sh).
# The person asked on 2026-12-30 (16:56Z) to run the cost of the pairs and FORESEE at once instead of behind the registered matches.
set -uo pipefail; ulimit -Su hard; SID_=$1; shift
U=$(id -un); [ "$(pgrep -c -u "$U" -s "$SID_")" -gt 0 ] || { echo "no such session of ours"; exit 1; }
again() { pkill -CONT -u "$U" -s "$SID_"; }
setsid bash -c "for _ in \$(seq 1260); do kill -0 $$ 2>/dev/null || break; sleep 10; done; pkill -CONT -u $U -s $SID_" > /dev/null 2>&1 < /dev/null &
trap again EXIT; trap 'exit 143' TERM INT HUP
[ -z "${NOW_BEAT:-}" ] || (while kill -0 $$ 2>/dev/null; do touch "$NOW_BEAT"; sleep 60; done) > /dev/null 2>&1 &
pkill -STOP -u "$U" -s "$SID_"; sleep 1; pkill -STOP -u "$U" -s "$SID_"; echo "$(date -u +%FT%TZ) $(hostname -s): $(pgrep -c -u "$U" -s "$SID_") processes of session $SID_ stopped"
"$@"; rc=$?
again; echo "$(date -u +%FT%TZ) $(hostname -s): they go on; the command ended with $rc"; exit $rc
