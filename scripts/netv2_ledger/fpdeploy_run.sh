#!/usr/bin/env bash
# bash fpdeploy_run.sh DIR : cooled 4.960B (new) and the deployed cooled 2.035B (old) against Foul Play, in alternating blocks (FPDEPLOY-PREREG.md)
set -uo pipefail
ulimit -Su hard
D=$(realpath "$1"); N=/vol/bitbucket/fr1226/porygon-ws-netv2; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
BLOCKS=${BLOCKS:-8}; PAIRS=${PAIRS:-252}; K=${K:-6}; SEED0=${SEED0:-8267300}
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 RUNTIME.sha256 || exit 1
export HC=$D/code TMPDIR; TMPDIR=$(mktemp -d /tmp/fpd.XXXX)
export PYTHONPATH="$D/code/scripts/netv2_ledger:$D/code/scripts/netv2_resume_20261214:$D/code/scripts/research"
mkdir -p "$D/blocks" "$D/runs" "$D/logs"
play() {  # ARM BLOCK TRY
  local arm=$1 b=$2 try=$3 out
  echo "PLAYING block $b $arm (try $try)" > "$D/STATUS"
  export OUTROOT=$D/runs/$arm-$b-$try; rm -rf "$OUTROOT"; mkdir -p "$OUTROOT"
  (cd "$N" && SLURM_SUBMIT_DIR=$N bash "$D/code/scripts/netv2_ledger/fp9_deploy.sbatch" "$D/$arm.pt" $((2 * PAIRS)) --gen 9 --seed $((SEED0 + b)) \
    --k "$K" --fp-iters 200000 --temperature 0.5) > "$D/logs/$arm-$b-$try.log" 2>&1 < /dev/null
  out=$(ls -d "$OUTROOT"/*/ 2>/dev/null | head -1)
  # what else the match runs on (Foul Play, server, engine) must not have changed under it
  sha256sum --check --quiet "$D/RUNTIME.sha256" >> "$D/problems.txt" 2>&1 || { echo "the runtime changed during block $b $arm" >> "$D/problems.txt"; exit 1; }
  [ -n "$out" ] && "$PY" "$D/code/scripts/netv2_ledger/fpdeploy_verdict.py" block "$out" "$PAIRS" > "$D/blocks/.$arm-$b" 2>> "$D/logs/verdict.err"
  local rc=$?
  if ((rc == 0)); then mv "$D/blocks/.$arm-$b" "$D/blocks/$arm-$b.json"; else echo "$(date -u +%FT%TZ) block $b $arm try $try not valid" >> "$D/problems.txt"; fi
  return $rc
}
for ((b = 0; b < BLOCKS; b++)); do
  if ((b % 2)); then order="old new"; else order="new old"; fi
  for arm in $order; do
    [ -s "$D/blocks/$arm-$b.json" ] && continue  # a restarted lane goes on where it stopped
    play $arm $b 1 || play $arm $b 2 || play $arm $b 3 || true
  done
done
"$PY" "$D/code/scripts/netv2_ledger/fpdeploy_verdict.py" decide "$D" "$BLOCKS" "$PAIRS" > "$D/.decision" && mv "$D/.decision" "$D/DECISION.json" || exit 1
rm -rf "$TMPDIR"
echo COMPLETE > "$D/STATUS"
