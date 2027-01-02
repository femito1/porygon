#!/usr/bin/env bash
# rehearse.sh : everything that has to pass before train.sh may start: train.sh as it is, on the A40 itself, in a folder of its own, with very short stages, its own seeds and its trainer killed once in the middle. budget.py
# checks every update's learning rate in the log and the optimizer's own at the end of each stage. Only if all of it passes, READY is written: the checksums of the code, of the list of opponents and of the
# start network, without which train.sh does not start. The control here is the real, finished one, so the times differ and the match must say MATCHED DECISIONS ONLY (the rehearsal has 0.5M steps, its games mean nothing).
set -u; ulimit -Su hard
R=${HR_ROOT:-/homes/fr1226/porygon-runs}; O=$R/halfrate; B=${HR_B:-/vol/bitbucket/fr1226/porygon-ws-netv2}
export HR_REHEARSAL=1 HR_TREE=$O/tree HR_DIR=${HR_REH:-/tmp}/halfrate-rehearsal-home HR_NEAR=${HR_NEAR:-/tmp/halfrate-rehearsal} HR_INLINE=${HR_REH:-/tmp}/halfrate-rehearsal-home/INLINE_CMD HR_SEED=9123970 HR_SEEDS="9159201 9159202"
export HR_M1=200000 HR_M2=400000 HR_CD=125000 HR_CKPT=80000 HR_FEW=1 HR_NSH=${HR_NSH:-2} HR_SP=20 HR_PAR=2 HR_TRAINER=porygon.v2.train
say() { echo "$(date -u +%FT%TZ) $*"; }
no() { say "NOT READY: $*"; exit 1; }
use="" killer="" main=""
trap 'kill $use $killer $main 2>/dev/null; wait 2>/dev/null' EXIT; trap 'exit 143' TERM INT
sum() { sha256sum "$1" | cut -c1-16; }
BASE=$B/council/sight-20261220/sight-300.pt; what="$(sum $O/CODE) $(sum $O/POOL) $(sum $BASE)"; rm -f $O/READY; [ ! -e $O/READY ] || no "an earlier READY can not be removed"
case $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) in *A40*) ;; *) no "not an A40";; esac
(cd $HR_TREE && sha256sum -c --quiet $O/CODE) || no "code"
. $B/pkmnbot/common.sh
[ ! -e $HR_DIR ] || mv "$HR_DIR" "$HR_DIR-before-$(date -u +%m%d-%H%M%S)" || no "$HR_DIR"
mkdir -p $HR_DIR $HR_NEAR && cp $O/CODE $O/POOL $HR_DIR/ && ln -s "$(readlink -f $O/control)" $HR_DIR/control && ln -s "$(readlink -f $O/control.pt)" $HR_DIR/control.pt || no "$HR_DIR"
(while sleep 15; do echo "$(date -u +%T) card $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) job $(awk '/^(anon|shmem) / {s += $2} END {printf "%.1f GB", s / 1e9}' /sys/fs/cgroup/system.slice/slurmstepd.scope/job_$SLURM_JOB_ID/memory.stat 2>/dev/null)"; done > $HR_DIR/use.txt) & use=$!
say "training"; bash $HR_TREE/scripts/netv2_halfrate/train.sh & main=$!
(until ls $HR_NEAR/ws-halfrate-"$SLURM_JOB_ID"/halfrate/second/run/checkpoints/ckpt_*.pt > /dev/null 2>&1; do sleep 0.5; done; sleep "${HR_KILL_AFTER:-5}"
 p=$(pgrep -P $main -f "$HR_TRAINER" | head -n 1); [ -n "$p" ] && kill -KILL "$p" && echo "$(date -u +%FT%TZ) trainer $p killed on purpose" | tee $HR_DIR/KILLED >> $HR_DIR/STATUS) & killer=$!
wait $main; rc=$?; main=""; kill $killer 2>/dev/null
[ $rc = 0 ] && [ -e $HR_DIR/DONE ] || no "train.sh ended with $rc: $(cat $HR_DIR/FAILED 2>/dev/null)"
for s in first second cd; do [ -s $HR_DIR/halfrate/$s/final.pt ] && [ -s $HR_DIR/halfrate/$s/CHECKED ] || no "halfrate $s is missing"; done
[ -s $HR_DIR/KILLED ] && [ "$(cat $HR_DIR/halfrate/second/starts)" = 2 ] && grep -q "halfrate second: from ckpt_.*seed 9124072" $HR_DIR/STATUS || no "the kill and the restart from a checkpoint were not seen"
grep -q '^NOT EQUAL TIME' $HR_DIR/TIME && grep -q '^MATCHED DECISIONS ONLY' $HR_DIR/eval/RESULT.txt || no "the match"
[ "$what" = "$(sum $O/CODE) $(sum $O/POOL) $(sum $BASE)" ] && (cd $HR_TREE && sha256sum -c --quiet $O/CODE) || no "the code changed meanwhile"
cat $HR_DIR/TIME
echo "$what" > $O/READY.tmp && [ "$(cat $O/READY.tmp)" = "$what" ] && mv $O/READY.tmp $O/READY || no "READY could not be written"
say "READY: most card memory $(awk '{print $3}' $HR_DIR/use.txt | sort -n | tail -n 1) MiB, most job memory $(awk '{print $(NF-1)}' $HR_DIR/use.txt | sort -n | tail -n 1) GB; $(cat $HR_DIR/halfrate/*/CHECKED | grep -oE '^[a-z ]+: whole|median [0-9]+ steps/s' | paste -sd' ')"
cp $HR_DIR/STATUS $O/rehearsal-STATUS.txt; rm -rf "$HR_DIR"  # it lay in this machine's memory
