#!/usr/bin/env bash
# fpfree2_run.sh DIR free|mix [pilot] : one arm of the replay against Foul Play (FREE-PREREG.md), both arms with the same repaired code, teams, clock rule and ceiling.
# `pilot`: 48 games on other teams, read for reliability only. Inside an allocation of its own (1 GPU, 24 cores).
set -uo pipefail
ulimit -Su hard
L=$(realpath "$1"); ARM=$2; B=/vol/bitbucket/fr1226/porygon-ws-netv2
case "$ARM" in free) MIN=0.0 TAU=0.0 ;; mix) MIN=0.01 TAU=0.01 ;; *) echo "arm free or mix, not '$ARM'" >&2; exit 2 ;; esac
N=1008 SEED=8274960 OUT=runs-$ARM; [ "${3:-}" = pilot ] && N=48 SEED=8266602 OUT=pilot-$ARM
STATUS=$L/STATUS-$OUT
(cd "$L" && sha256sum --check --quiet REGISTRATION.sha256) || { echo "FAILED registration" > "$STATUS"; exit 1; }
[ -e "$L/$OUT" ] && { echo "$L/$OUT exists: not played twice" >&2; exit 1; }
mkdir -p "$L/$OUT"; echo "PLAYING $(date -u +%FT%TZ) $(hostname)" > "$STATUS"
TMPDIR=$(mktemp -d /tmp/fpf.XXXX) || exit 1
export HC=$L/code OUTROOT=$L/$OUT TMPDIR
cd "$B" || exit 1
SLURM_SUBMIT_DIR=$B bash "$HC/scripts/netv2_ledger/fp9_deep.sbatch" "$L/net.pt" $N --gen 9 --seed $SEED --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
  --deep '{"weights": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], "worlds": 64, "chunk": 64, "seconds": 30, "device": "cuda", "first": 1.0, "later": 1.0, "other": "'"$L/P4.pt"'", "min_prob": '$MIN', "tau": '$TAU'}' > "$L/$OUT.log" 2>&1
RC=$?
echo "ENDED $(date -u +%FT%TZ) exit $RC, $(cat "$L/$OUT"/foulplay-*/battles.jsonl 2>/dev/null | wc -l) of $N games; fp_audit.py decides whether it is fit" > "$STATUS"
