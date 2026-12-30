#!/usr/bin/env bash
# rehearse.sh : everything that has to pass before train.sh may start: train.sh as it is, on the A40 itself, in a folder of its own, with very short stages, its own seeds, its trainer killed once in the middle, and with the
# trainer started through auxcheck.py, which checks on a real minibatch that the side tasks' gradient is gone. Only if all of it passes, READY is written: the checksums of the code, of the list of opponents and of the
# start network, without which train.sh does not start. The control here is the real, finished one, so the times differ and the match must say MATCHED DECISIONS ONLY (the rehearsal has 0.5M steps, its games mean nothing).
set -u; ulimit -Su hard
R=${NX_ROOT:-/homes/fr1226/porygon-runs}; O=$R/noaux; B=${NX_B:-/vol/bitbucket/fr1226/porygon-ws-netv2}
export NX_REHEARSAL=1 NX_TREE=$O/tree NX_DIR=$R/noaux-rehearsal NX_NEAR=${NX_NEAR:-/tmp/noaux-rehearsal} NX_INLINE=$R/noaux-rehearsal/INLINE_CMD NX_SEED=9123950 NX_SEEDS="9139201 9139202"
export NX_M1=200000 NX_M2=400000 NX_CD=125000 NX_CKPT=80000 NX_FEW=1 NX_NSH=${NX_NSH:-2} NX_SP=20 NX_PAR=2 NX_TRAINER=${NX_TRAINER:-scripts.netv2_noaux.auxcheck}
say() { echo "$(date -u +%FT%TZ) $*"; }
no() { say "NOT READY: $*"; exit 1; }
use="" killer="" main=""
trap 'kill $use $killer $main 2>/dev/null; wait 2>/dev/null' EXIT; trap 'exit 143' TERM INT
sum() { sha256sum "$1" | cut -c1-16; }
BASE=$B/council/sight-20261220/sight-300.pt; what="$(sum $O/CODE) $(sum $O/POOL) $(sum $BASE)"; rm -f $O/READY; [ ! -e $O/READY ] || no "an earlier READY can not be removed"
case $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) in *A40*) ;; *) no "not an A40";; esac
(cd $NX_TREE && sha256sum -c --quiet $O/CODE) || no "code"
. $B/pkmnbot/common.sh
[ ! -e $NX_DIR ] || mv "$NX_DIR" "$NX_DIR-before-$(date -u +%m%d-%H%M%S)" || no "$NX_DIR"
mkdir -p $NX_DIR $NX_NEAR && cp $O/CODE $O/POOL $NX_DIR/ && ln -s "$(readlink -f $O/control)" $NX_DIR/control && ln -s "$(readlink -f $O/control.pt)" $NX_DIR/control.pt || no "$NX_DIR"
(while sleep 15; do echo "$(date -u +%T) card $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) job $(awk '/^(anon|shmem) / {s += $2} END {printf "%.1f GB", s / 1e9}' /sys/fs/cgroup/system.slice/slurmstepd.scope/job_$SLURM_JOB_ID/memory.stat 2>/dev/null)"; done > $NX_DIR/use.txt) & use=$!
say "training"; bash $NX_TREE/scripts/netv2_noaux/train.sh & main=$!
(until ls $NX_NEAR/ws-noaux-"$SLURM_JOB_ID"/noaux/second/run/checkpoints/ckpt_*.pt > /dev/null 2>&1; do sleep 0.5; done; sleep "${NX_KILL_AFTER:-5}"
 p=$(pgrep -P $main -f "$NX_TRAINER" | head -n 1); [ -n "$p" ] && kill -KILL "$p" && echo "$(date -u +%FT%TZ) trainer $p killed on purpose" | tee $NX_DIR/KILLED >> $NX_DIR/STATUS) & killer=$!
wait $main; rc=$?; main=""; kill $killer 2>/dev/null
[ $rc = 0 ] && [ -e $NX_DIR/DONE ] || no "train.sh ended with $rc: $(cat $NX_DIR/FAILED 2>/dev/null)"
for s in first second cd; do [ -s $NX_DIR/noaux/$s/final.pt ] && [ -s $NX_DIR/noaux/$s/CHECKED ] || no "noaux $s is missing"; grep -q '^AUXCHECK passed' $NX_DIR/noaux/$s/stdout.log || no "noaux $s: the side tasks' gradient was not checked"; done
[ -s $NX_DIR/KILLED ] && [ "$(cat $NX_DIR/noaux/second/starts)" = 2 ] && grep -q "noaux second: from ckpt_.*seed 9124052" $NX_DIR/STATUS || no "the kill and the restart from a checkpoint were not seen"
grep -q '^NOT EQUAL TIME' $NX_DIR/TIME && grep -q '^MATCHED DECISIONS ONLY' $NX_DIR/eval/RESULT.txt || no "the match"
[ "$what" = "$(sum $O/CODE) $(sum $O/POOL) $(sum $BASE)" ] && (cd $NX_TREE && sha256sum -c --quiet $O/CODE) || no "the code changed meanwhile"
grep -h '^AUXCHECK minibatch' $NX_DIR/noaux/*/stdout.log
echo "$what" > $O/READY.tmp && [ "$(cat $O/READY.tmp)" = "$what" ] && mv $O/READY.tmp $O/READY || no "READY could not be written"
say "READY: most card memory $(awk '{print $3}' $NX_DIR/use.txt | sort -n | tail -n 1) MiB, most job memory $(awk '{print $(NF-1)}' $NX_DIR/use.txt | sort -n | tail -n 1) GB; $(cat $NX_DIR/noaux/*/CHECKED | grep -oE '^[a-z ]+: whole|median [0-9]+ steps/s' | paste -sd' ')"
