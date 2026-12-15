#!/usr/bin/env bash
# Waits for the distillation chain to finish and the smoke games to exist, then plays the registered arm.
set -uo pipefail
ulimit -Su hard
L=$1; B=/vol/bitbucket/fr1226/porygon-ws-netv2; DIST=$B/council/distill-20261215
until grep -qs 'COMPLETE\|FAILED' "$DIST/STATUS"; do sleep 120; done
until f=$(ls "$L"/runs-smoke/*/results.jsonl 2>/dev/null | head -1) && [ -n "$f" ] && [ "$(grep -c . "$f")" -ge 2 ]; do sleep 120; done
echo PLAYING > "$L/STATUS"
export HC=$L/code OUTROOT=$L/runs TMPDIR=$(mktemp -d /tmp/fph.XXXX)
cd "$B" && SLURM_SUBMIT_DIR=$B bash "$L/code/scripts/netv2_ledger/fp9_honest.sbatch" "$L/cooled-4960.pt" 1008 --gen 9 --seed 8274960 \
  --k 4 --fp-iters 200000 --temperature 0.5 --universes 16 > "$L/arm.log" 2>&1
echo "DONE exit $?" > "$L/STATUS"
