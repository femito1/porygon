#!/usr/bin/env bash
# fpmix_run.sh DIR WAIT_FOR : FPMIX of PERSONA-PREREG.md: the teams, client and settings of FPDEEP with the simulated opponent MIX. First waits until the status file WAIT_FOR says DONE.
set -uo pipefail
ulimit -Su hard
L=$(realpath "$1"); B=/vol/bitbucket/fr1226/porygon-ws-netv2
until grep -q '^DONE' "$2"; do sleep 30; done; sleep 20
cd "$L" && sha256sum --check --quiet REGISTRATION.sha256 || { echo "FAILED registration" > "$L/STATUS"; exit 1; }
N=1008 SEED=8274960 OUT=runs; [ "${3:-}" = smoke ] && N=24 SEED=8266602 OUT=runs-smoke
echo "PLAYING ${3:-}" > "$L/STATUS"; mkdir -p "$L/$OUT"
export HC=$L/code OUTROOT=$L/$OUT TMPDIR=$(mktemp -d /tmp/fpm.XXXX)
cd "$B" && SLURM_SUBMIT_DIR=$B bash "$L/code/scripts/netv2_ledger/fp9_deep.sbatch" "$L/net.pt" $N --gen 9 --seed $SEED --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
  --deep '{"weights": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], "worlds": 64, "chunk": 64, "seconds": 300, "device": "cuda", "first": 1.0, "later": 1.0, "other": "'"$L/P4.pt"'"}' > "$L/$OUT.log" 2>&1
echo "DONE ${3:-} exit $?" > "$L/STATUS"
