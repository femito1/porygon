#!/usr/bin/env bash
# [LANE=name K=instances] bash fpdeploy_run.sh DIR : cooled 4.960B (new) and the deployed cooled 2.035B (old) against Foul Play, in alternating blocks (FPDEPLOY-PREREG.md)
set -uo pipefail
ulimit -Su hard
D=$(realpath "$1"); N=/vol/bitbucket/fr1226/porygon-ws-netv2; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
BLOCKS=${BLOCKS:-8}; PAIRS=${PAIRS:-252}; K=${K:-6}; SEED0=${SEED0:-8267300}
LANE=${LANE:-main}; ST=$D/STATUS.$LANE  # several lanes may share the blocks; a lane plays both networks of every block it takes
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$ST"' EXIT
cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 RUNTIME.sha256 || exit 1
export HC=$D/code TMPDIR; TMPDIR=$(mktemp -d /tmp/fpd.XXXX)
export PYTHONPATH="$D/code/scripts/netv2_ledger:$D/code/scripts/netv2_resume_20261214:$D/code/scripts/research"
PORT=$((52000 + (SLURM_JOB_ID % 800) * 16 + 8))  # as fp9_deploy.sbatch
mkdir -p "$D/blocks" "$D/runs" "$D/logs" "$D/claims"
play() {  # ARM BLOCK TRY
  local arm=$1 b=$2 try=$3 out
  echo "PLAYING block $b $arm (try $try)" > "$ST"
  export OUTROOT=$D/runs/$arm-$b-$try; rm -rf "$OUTROOT"; mkdir -p "$OUTROOT"
  (cd "$N" && SLURM_SUBMIT_DIR=$N timeout -k 120 "${TRY_S:-14400}" bash "$D/code/scripts/netv2_ledger/fp9_deploy.sbatch" "$D/$arm.pt" $((2 * PAIRS)) --gen 9 --seed $((SEED0 + b)) \
    --k "$K" --fp-iters 200000 --temperature 0.5) > "$D/logs/$arm-$b-$try.log" 2>&1 < /dev/null
  local done_rc=$?
  if ((done_rc == 124 || done_rc == 137)); then  # over its time limit (a block takes about 1.6 hours): make sure that nothing of it is left
    echo "$(date -u +%FT%TZ) block $b $arm try $try killed at its time limit" >> "$D/problems.txt"
    pkill -KILL -u "$USER" -f "^node pokemon-showdown start --skip-build --no-security $PORT\$"; pkill -KILL -u "$USER" -f "run.py --websocket-uri ws://localhost:$PORT/"; sleep 5
    return 1
  fi
  out=$(ls -d "$OUTROOT"/*/ 2>/dev/null | head -1)
  # what else the match runs on (Foul Play, server, engine) must not have changed under it
  sha256sum --check --quiet "$D/RUNTIME.sha256" >> "$D/problems.txt" 2>&1 || { echo "the runtime changed during block $b $arm" >> "$D/problems.txt"; exit 1; }
  [ -n "$out" ] && "$PY" "$D/code/scripts/netv2_ledger/fpdeploy_verdict.py" block "$out" "$PAIRS" > "$D/blocks/.$arm-$b" 2>> "$D/logs/verdict.err"
  local rc=$?
  if ((rc == 0)); then mv "$D/blocks/.$arm-$b" "$D/blocks/$arm-$b.json"; else echo "$(date -u +%FT%TZ) block $b $arm try $try not valid" >> "$D/problems.txt"; fi
  return $rc
}
for ((b = 0; b < BLOCKS; b++)); do
  if mkdir "$D/claims/$b" 2>/dev/null; then  # a block taken over from a dead lane starts again with both networks: never two machines in one block
    for arm in new old; do
      if [ -e "$D/blocks/$arm-$b.json" ]; then mv "$D/blocks/$arm-$b.json" "$D/logs/dropped-$arm-$b-$(date +%s).json"; echo "$(date -u +%FT%TZ) block $b $arm dropped unread: new lane $LANE" >> "$D/problems.txt"; fi
    done
    echo "$LANE $(hostname) K=$K" > "$D/claims/$b/lane"
  fi
  [ "$(cat "$D/claims/$b/lane" 2>/dev/null)" = "$LANE $(hostname) K=$K" ] || continue  # another lane's block; a restarted lane keeps its own
  if ((b % 2)); then order="old new"; else order="new old"; fi
  for arm in $order; do
    [ -s "$D/blocks/$arm-$b.json" ] && continue  # a restarted lane goes on where it stopped
    play $arm $b 1 || play $arm $b 2 || play $arm $b 3 || true
  done
done
"$PY" "$D/code/scripts/netv2_ledger/fpdeploy_verdict.py" decide "$D" "$BLOCKS" "$PAIRS" > "$D/.decision.$LANE" || exit 1
rm -rf "${TMPDIR:?}"
if grep -q '"decision": "NONE YET' "$D/.decision.$LANE"; then  # only a final verdict is ever published
  echo "WAITING: some blocks have no valid result yet, see .decision.$LANE" > "$ST"
else
  mv "$D/.decision.$LANE" "$D/DECISION.json" || exit 1
  echo COMPLETE | tee "$D/STATUS" > "$ST"
fi
