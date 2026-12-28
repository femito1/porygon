#!/usr/bin/env bash
# rehearse.sh : everything that has to pass before train.sh may start on the A40, on a T4 whose job trains nothing: the check on the graphics card, then train.sh as it is in a folder of its own (SIZE's settings for
# that card: micro-batch 1,024, 96 opponents on the card; very short stages; its own seeds for training and match) with its trainer killed once in the middle. Only if all of it passes, READY is written:
# the checksums of the code, of the list of opponents and of the start network, without which train.sh does not start.
set -u; ulimit -Su hard
R=${TM_ROOT:-/homes/fr1226/porygon-runs}; O=$R/teramatch; B=${TM_B:-/vol/bitbucket/fr1226/porygon-ws-netv2}; PY=${TM_PY:-/vol/bitbucket/fr1226/gloria/.venv/bin/python}
export TM_REHEARSAL=1 TM_TREE=$O/tree TM_DIR=$R/teramatch-rehearsal TM_NEAR=${TM_NEAR:-/tmp/teramatch-rehearsal} TM_INLINE=$R/teramatch-rehearsal/INLINE_CMD TM_SEED=9123900 TM_SEEDS="9139101 9139102"
export TM_M1=200000 TM_M2=400000 TM_CD=125000 TM_CKPT=80000 TM_MICRO=1024 TM_CACHE=96 TM_CACHE_CPU=0 TM_FEW=1 TM_NSH=${TM_NSH:-2} TM_SP=20 TM_PAR=2 TM_WORKERS=3
say() { echo "$(date -u +%FT%TZ) $*"; }
no() { say "NOT READY: $*"; exit 1; }
use="" killer="" main=""
trap 'kill $use $killer $main 2>/dev/null; wait 2>/dev/null' EXIT; trap 'exit 143' TERM INT
sum() { sha256sum "$1" | cut -c1-16; }
BASE=$B/council/sight-20261220/sight-300.pt; what="$(sum $O/CODE) $(sum $O/POOL) $(sum $BASE)"; rm -f $O/READY $O/gpucheck.txt; [ ! -e $O/READY ] && [ ! -e $O/gpucheck.txt ] || no "an earlier READY or gpucheck.txt can not be removed"
(cd $TM_TREE && sha256sum -c --quiet $O/CODE) || no "code"
grep -q "^$(wc -l < $O/POOL) files, " $O/poolcheck.txt && ! grep -qE 'UNREADABLE|NO damage|Error' $O/poolcheck.txt || no "the opponents have not all been opened (poolcheck.txt)"
if [ -z "${TM_ROOT:-}" ]; then  # the size test's rehearsal fills this card
  until [ "$(grep -c "a test: not scored" $R/rehearse3.txt)" -ge 2 ] || ! pgrep -u "$USER" -f size-new/final.sh > /dev/null; do sleep 20; done; sleep 30
fi
. $B/pkmnbot/common.sh
say "graphics card"; (cd $O && PYTHONPATH=$TM_TREE/src:$TM_TREE OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $PY -u -m scripts.netv2_teramatch.gpucheck $BASE --micro 1024) > $O/gpucheck.txt 2>&1; rc=$?
[ $rc = 0 ] && grep -q '^ACCEPTED' $O/gpucheck.txt || no "the check on the graphics card: $(tail -n 1 $O/gpucheck.txt | cut -c1-300)"; say "$(grep '^ACCEPTED' $O/gpucheck.txt)"
[ ! -e $TM_DIR ] || mv "$TM_DIR" "$TM_DIR-before-$(date -u +%m%d-%H%M%S)" || no "$TM_DIR"
mkdir -p $TM_DIR $TM_NEAR && cp $O/CODE $O/POOL $TM_DIR/ || no "$TM_DIR"
(while sleep 15; do echo "$(date -u +%T) card $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) job $(awk '/^(anon|shmem) / {s += $2} END {printf "%.1f GB", s / 1e9}' /sys/fs/cgroup/system.slice/slurmstepd.scope/job_$SLURM_JOB_ID/memory.stat 2>/dev/null)"; done > $TM_DIR/use.txt) & use=$!
say "training"; bash $TM_TREE/scripts/netv2_teramatch/train.sh & main=$!
(until ls $TM_NEAR/ws-teramatch-"$SLURM_JOB_ID"/control/second/run/checkpoints/ckpt_*.pt > /dev/null 2>&1; do sleep 0.5; done; sleep "${TM_KILL_AFTER:-5}"
 p=$(pgrep -P $main -f porygon.v2.train | head -n 1); [ -n "$p" ] && kill -KILL "$p" && echo "$(date -u +%FT%TZ) trainer $p killed on purpose" | tee $TM_DIR/KILLED >> $TM_DIR/STATUS) & killer=$!
wait $main; rc=$?; main=""; kill $killer 2>/dev/null
[ $rc = 0 ] && [ -e $TM_DIR/DONE ] || no "train.sh ended with $rc: $(cat $TM_DIR/FAILED 2>/dev/null)"
for a in control tera; do for s in first second cd; do [ -s $TM_DIR/$a/$s/final.pt ] && [ -s $TM_DIR/$a/$s/CHECKED ] || no "$a $s is missing"; done; done
[ -s $TM_DIR/KILLED ] && [ "$(cat $TM_DIR/control/second/starts)" = 2 ] && grep -q "control second: from ckpt_.*seed 9124002" $TM_DIR/STATUS || no "the kill and the restart from a checkpoint were not seen"
grep -qE '^(ADVANCE|CLOSED|UNDECIDED)' $TM_DIR/eval/RESULT.txt || no "the match"
[ "$what" = "$(sum $O/CODE) $(sum $O/POOL) $(sum $BASE)" ] && (cd $TM_TREE && sha256sum -c --quiet $O/CODE) || no "the code changed meanwhile"
echo "$what" > $O/READY.tmp && [ "$(cat $O/READY.tmp)" = "$what" ] && mv $O/READY.tmp $O/READY || no "READY could not be written"
say "READY: most card memory $(awk '{print $3}' $TM_DIR/use.txt | sort -n | tail -n 1) MiB, most job memory $(awk '{print $(NF-1)}' $TM_DIR/use.txt | sort -n | tail -n 1) GB; $(cat $TM_DIR/*/*/CHECKED | grep -oE '^[a-z ]+: whole|median [0-9]+ steps/s' | paste -sd' ')"
