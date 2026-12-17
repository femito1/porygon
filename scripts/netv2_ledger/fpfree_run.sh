#!/usr/bin/env bash
# fpfree_run.sh DIR [smoke] : FPFREE of FREE-PREREG.md: the teams, client and settings of FPMIX; every legal move is searched and the prior counts for nothing.
set -uo pipefail
ulimit -Su hard
L=$(realpath "$1"); B=/vol/bitbucket/fr1226/porygon-ws-netv2
cd "$L" && sha256sum --check --quiet REGISTRATION.sha256 || { echo "FAILED registration" > "$L/STATUS"; exit 1; }
N=1008 SEED=8274960 OUT=runs; [ "${2:-}" = smoke ] && N=24 SEED=8266602 OUT=runs-smoke
echo "PLAYING ${2:-}" > "$L/STATUS"; mkdir -p "$L/$OUT"
export HC=$L/code OUTROOT=$L/$OUT TMPDIR=$(mktemp -d /tmp/fpf.XXXX)
cd "$B" && SLURM_SUBMIT_DIR=$B bash "$L/code/scripts/netv2_ledger/fp9_deep.sbatch" "$L/net.pt" $N --gen 9 --seed $SEED --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
  --deep '{"weights": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], "worlds": 64, "chunk": 64, "seconds": 300, "device": "cuda", "first": 1.0, "later": 1.0, "other": "'"$L/P4.pt"'", "min_prob": 0.0, "tau": 0.0}' > "$L/$OUT.log" 2>&1
echo "DONE ${2:-} exit $?" > "$L/STATUS"
