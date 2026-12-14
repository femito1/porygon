#!/usr/bin/env bash
set -euo pipefail
D=${1:?fresh run directory}
G=/vol/bitbucket/fr1226/gloria
N=/vol/bitbucket/fr1226/porygon-ws-netv2/council/dense-tera-20261206
C=/vol/bitbucket/fr1226/porygon-ws-fastenv
focal=$C/nets/g9q-cd-2035.04M.pt
opponent=$N/parent/ckpt_03935015913.pt
PY=$G/.venv/bin/python
scratch=$(mktemp -d /tmp/free-entry.XXXXXX)
printf '%s\n' "$scratch" > "$D/SCRATCH"
trap 'rc=$?; if ((rc)); then printf "FAILED exit %d\n" "$rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
date -u +%FT%TZ > "$D/STARTED"
printf 'PREFLIGHT\n' > "$D/STATUS"
cd "$D/source"
export PYTHONPATH="$PWD/src:$PWD" PORYGON_PS="$C/ps-2026-11" PORYGON_NODE="$G/.node/bin/node"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
{
    sha256sum --strict --check SOURCE.sha256
    (cd "$N" && sha256sum --strict --check PS_BUILD.sha256)
    printf '%s  %s\n' \
      de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6 "$focal" \
      ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3 "$opponent" | sha256sum -c -
} > "$D/preflight.log"

run() {
    local phase=$1 games=$2 reps=$3 seed=$4
    printf '%s\n' "$phase" > "$D/STATUS"
    if [[ "$phase" == smoke && -s recovered-smoke.jsonl ]]; then
        cp recovered-smoke.jsonl "$scratch/$phase.jsonl"
    else
        "$PY" -m scripts.netv2_early_turn.free_entry --focal "$focal" --opponent "$opponent" \
          --seed "$seed" --games "$games" --replicates "$reps" --out "$scratch/$phase.jsonl"
    fi
    python3 - "$scratch/$phase.jsonl" "$games" "$reps" "$seed" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    config = json.loads(stream.readline())
assert [config[key] for key in ("games", "replicates", "seed")] == list(map(int, sys.argv[2:]))
assert config["sha256"] == [
    "de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6",
    "ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3",
]
PY
    python3 -m scripts.netv2_early_turn.free_entry --audit "$scratch/$phase.jsonl" > "$scratch/$phase.audit.json"
    cp "$scratch/$phase.audit.json" "$D/$phase.audit.json"
    gzip -nc "$scratch/$phase.jsonl" > "$D/$phase.jsonl.gz"
}

run smoke 32 4 8264885
python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["replacement"].get("used",0)>0' "$scratch/smoke.audit.json"
run primary 240 8 8264884
python3 - "$scratch/primary.audit.json" > "$D/VERDICT.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    audit = json.load(stream)
assert audit["originals"] == 240
effect = audit["stay_minus_switch"]
lo, hi = effect["ci95"]
mean = effect["estimate"]
if mean >= 0.0075 and lo > 0:
    decision = "ADVANCE_STAY"
elif mean <= -0.0075 and hi < 0:
    decision = "ADVANCE_SWITCH"
else:
    decision = "UNRESOLVED"
print(json.dumps({"decision": decision, "audit": audit}, indent=2))
PY
date -u +%FT%TZ > "$D/FINISHED"
printf 'COMPLETE\n' > "$D/STATUS"
