#!/usr/bin/env bash
# gap.sh END [WORKERS] : run.sh in the time in which the match card waits for MAIN7085's challenger (Codex astra, 2026-12-30 16:11Z). Everything of it is killed at END (epoch seconds) or as soon as a state of the main training at or above 7,085.69M is there, before the challenger's cooldown takes the card (challenger.sh looks once a minute for base.pt). Finished pairs stay.
set -uo pipefail; ulimit -Su hard; S=${P_RUNS:-/homes/fr1226/porygon-runs}; B=${P_BIG:-/vol/bitbucket/fr1226/porygon-ws-netv2}; export P_HOME=${P_HOME:-$S/pairgrad}; P=$P_HOME END=$1 N=${2:-5}
say() { echo "$(date -u +%FT%TZ) gap ($(hostname -s)): $*" | tee -a "$P/STATUS"; }
seen() { local f n; [ ! -e "$S/main7085/challenger/base.pt" ] && [ ! -e "$S/main7085/challenger/base.pt.tmp" ] || return 0
  for f in "$S"/sighted/ckpt/ckpt_*.pt "$B"/runs/r1/*/G9q/checkpoints/ckpt_0[78]*.pt; do n=${f##*/ckpt_}; n=${n%.pt}; case $n in *[!0-9]*|"") continue;; esac; [ $((10#$n)) -lt 7085690000 ] || return 0; done; return 1; }
! seen || { say "not started: the challenger's state is there"; exit 1; }
[ "$(date +%s)" -lt "$END" ] || { say "not started: too late"; exit 1; }
cp "$P/run.sh" "$P/run-gap.sh"; P_SECONDS=$((END - $(date +%s))) setsid bash "$P/run-gap.sh" "$N" > "$P/gap.out" 2>&1 < /dev/null & r=$!; why=
while kill -0 $r 2>/dev/null; do ! seen || { why="the challenger's state is there"; break; }; [ "$(date +%s)" -lt "$END" ] || { why="the end of the gap"; break; }; sleep "${P_AGAIN:-3}"; done
[ -z "$why" ] || { pkill -KILL -s $r; say "stopped: $why; $(ls "$P"/out/pair-0[0-6][0-9].npz 2>/dev/null | wc -l) of 64 kept"; exit 1; }
wait $r
