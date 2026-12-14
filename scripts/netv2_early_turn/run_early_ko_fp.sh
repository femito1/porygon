#!/usr/bin/env bash
# Run a collection pilot on the existing data allocation, from a registered source bundle.
set -euo pipefail
D=${1:?fresh run directory}
ulimit -u "$(ulimit -Hu)"
G=/vol/bitbucket/fr1226/gloria
C=/vol/bitbucket/fr1226/porygon-ws-fastenv
OLD=$C/council/early-search-fp-primary-gpu-gate-20261207
PY=$G/.venv/bin/python
NODE=$G/.node/bin/node
NET=$C/nets/g9q-cd-2035.04M.pt
BUILD=7b02eb39878f4b486f658a752b38c161379bd352
concurrency=3
cpus=6
block_timeout=45
smoke_seed=8264881
primary_seed=8264882
primary_pairs=24
if [[ ${2:-} == --threat-replication ]]; then
    concurrency=2
    cpus=4
    block_timeout=140
    smoke_seed=8264892
    primary_seed=8264893
    primary_pairs=64
fi
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/early-ko-fp.XXXXXX")
printf '%s\n' "$stage" > "$D/SCRATCH"
trap 'rc=$?; if ((rc)); then printf "FAILED exit %d\n" "$rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
date -u +%FT%TZ > "$D/STARTED"
printf 'PREFLIGHT\n' > "$D/STATUS"
(
    cd "$D/source"
    sha256sum --strict --check SOURCE.sha256
    printf '%s  %s\n' de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6 "$NET" | sha256sum -c -
    sha256sum --strict --check "$OLD/INPUTS.sha256"
) > "$D/preflight.log"
cp -a "$OLD/primary/code" "$stage/code"
for path in scripts/fastenv/netsearch_slot.sh scripts/fastenv/capture_bench_replays.js \
            scripts/netv2_early_turn/early_ko.py scripts/resim_inputlog.js; do
    install -D "$D/source/$path" "$stage/code/$path"
done
mkdir "$stage/builds"
ln -s "$C/.showdown-eval" "$stage/builds/$BUILD"

run() {
    local phase=$1 pairs=$2 seed=$3
    local out=$D/$phase
    mkdir "$out"
    ln -s "$stage/code" "$out/code"
    {
        printf "NAME=early-ko-fp\nGEN=9\nTAG=%s\n" "$seed"
        printf "OPP='foulplay:ms=1000,parallelism=1,iters=200000'\n"
        printf "ARMS=('lookahead:%s,margin=inf,temperature=0.5,worlds=8,workers=2,device=cpu,leaf_device=cpu,seed=%s')\n" "$NET" "$seed"
        printf 'BLOCK_PAIRS=%s\nBLOCKS=1\nCONC=%s\nMIN_CPUS=%s\nFUTILITY=\nBLOCK_TIMEOUT_MIN=%s\nCAPTURE_REPLAYS=1\n' \
            "$pairs" "$concurrency" "$cpus" "$block_timeout"
    } > "$out/plan.env"
    printf '%s\n' "$phase" > "$D/STATUS"
    NS_SNAPSHOT=1 NS_ROOT="$C" NS_LOCAL="$stage/$phase-slot" NS_PREREAD=0 \
      bash "$stage/code/scripts/fastenv/netsearch_slot.sh" "$out/plan.env" "$out" > "$out/slot.log" 2>&1
    test ! -e "$out/HARNESS_FAIL"
    test ! -e "$out/ITERS_MISMATCH"
    local block=$out/arm-1/block-1
    test ! -s "$block/gate.jsonl"
    "$PY" - "$block/replays" > "$stage/$phase.input.jsonl" <<'PY'
import json
from pathlib import Path
import sys

for path in sorted(Path(sys.argv[1]).rglob("*.log.json")):
    row = json.loads(path.read_text())
    print(json.dumps({
        "id": row["roomid"],
        "inputlog": "\n".join(row["inputLog"]),
        "log": "\n".join(row["log"]),
    }))
PY
    gzip -nc "$stage/$phase.input.jsonl" > "$out/inputs.jsonl.gz"
    "$NODE" "$stage/code/scripts/resim_inputlog.js" --builds "$stage/builds" \
      --fallback "$BUILD" "$stage/$phase.input.jsonl" "$stage/$phase.resim.jsonl"
    gzip -nc "$stage/$phase.resim.jsonl" > "$out/resim.jsonl.gz"
    PYTHONPATH="$stage/code" "$PY" -m scripts.netv2_early_turn.early_ko \
      "$block" "$out/resim.jsonl.gz" --pairs "$pairs" > "$out/AUDIT.json"
    (
        cd "$out"
        sha256sum plan.env inputs.jsonl.gz resim.jsonl.gz AUDIT.json \
          arm-1/block-1/{battles.jsonl,results.jsonl,ITERS_OK} > EVIDENCE.sha256
    )
}

run smoke 2 "$smoke_seed"
run primary "$primary_pairs" "$primary_seed"
date -u +%FT%TZ > "$D/FINISHED"
printf 'COMPLETE\n' > "$D/STATUS"
