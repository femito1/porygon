#!/usr/bin/env bash
# fpdeep_run.sh DIR [smoke] : D8F as an online client against Foul Play on the teams of seed 8274960 (DEEP-PREREG.md, FPDEEP)
set -uo pipefail
ulimit -Su hard
L=$(realpath "$1"); B=/vol/bitbucket/fr1226/porygon-ws-netv2
cd "$L" && sha256sum --check --quiet REGISTRATION.sha256 || { echo "FAILED registration" > "$L/STATUS"; exit 1; }
N=1008 SEED=8274960 OUT=runs; [ "${2:-}" = smoke ] && N=24 SEED=8266602 OUT=runs-smoke
echo "PLAYING ${2:-}" > "$L/STATUS"; mkdir -p "$L/$OUT"
export HC=$L/code OUTROOT=$L/$OUT TMPDIR=$(mktemp -d /tmp/fpd.XXXX)
cd "$B" && SLURM_SUBMIT_DIR=$B bash "$L/code/scripts/netv2_ledger/fp9_deep.sbatch" "$L/net.pt" $N --gen 9 --seed $SEED --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
  --deep '{"weights": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], "worlds": 64, "chunk": 64, "seconds": 300, "device": "cuda"}' > "$L/$OUT.log" 2>&1
echo "DONE ${2:-} exit $?" > "$L/STATUS"
