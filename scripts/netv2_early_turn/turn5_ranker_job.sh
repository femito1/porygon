#!/usr/bin/env bash
set -euo pipefail

D=$(cd "$1" && pwd)
N=/vol/bitbucket/fr1226/porygon-ws-netv2/council
T=$N/dense-tera-20261206
P=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
PY=$G/.venv/bin/python
focal=$P/nets/g9q-cd-2035.04M.pt
current=$T/parent/ckpt_03935015913.pt
older=$P/nets/g9q-cd-1355.04M.pt
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/turn5-ranker.XXXXXX")
printf '%s\n' "$scratch" > "$D/SCRATCH"
trap 'rc=$?; if ((rc)); then printf "FAILED exit %s\n" "$rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
cd "$D"
printf 'PREFLIGHT\n' > STATUS
date -u +%FT%TZ > STARTED
sha256sum --check REGISTRATION.sha256
cd "$D/code"
export PYTHONPATH="$PWD/src:$PWD" PORYGON_PS="$P/ps-2026-11" PORYGON_NODE="$G/.node/bin/node"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
{
  (cd "$T" && sha256sum --check CODE.sha256 && sha256sum --check PS_BUILD.sha256)
  printf '%s  %s\n' \
    de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6 "$focal" \
    ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3 "$current" \
    23593a3138cd17a5a010e42ca9cca1604b4ee98081e64df1c4ee7f49533886cd "$older" | sha256sum --check
} > "$D/preflight.log"

pilot() {
  local label=$1 seed=$2 games=$3 reps=$4 batch=$5 opponent=$6
  printf '%s\n' "$label" > "$D/STATUS"
  "$PY" -m scripts.netv2_early_turn.pilot --headroom --ranker-features \
    --focal "$focal" --opponent "$opponent" --seed "$seed" --games "$games" \
    --replicates "$reps" --batch "$batch" --out "$scratch/$label.jsonl"
  "$PY" -m scripts.netv2_early_turn.audit "$scratch/$label.jsonl" > "$D/$label.audit.json"
  gzip -n -c "$scratch/$label.jsonl" > "$D/$label.jsonl.gz.incoming"
  mv "$D/$label.jsonl.gz.incoming" "$D/$label.jsonl.gz"
}

pilot smoke-train 8264847 2 2 2 "$current"
pilot smoke-primary 8264848 2 2 2 "$current"
pilot smoke-shift 8264849 2 2 2 "$older"
"$PY" -m scripts.netv2_early_turn.ranker "$scratch/smoke-train.jsonl" \
  "$scratch/smoke-primary.jsonl" "$scratch/smoke-shift.jsonl" > "$D/SMOKE.json"
pilot train 8264850 256 8 32 "$current"
pilot primary 8264851 384 8 32 "$current"
pilot shift 8264852 384 8 32 "$older"
"$PY" -m scripts.netv2_early_turn.ranker "$scratch/train.jsonl" \
  "$scratch/primary.jsonl" "$scratch/shift.jsonl" > "$scratch/ranker.json"
"$PY" - "$scratch/ranker.json" > "$D/VERDICT.json.incoming" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
primary, shift = result["holdouts"]
assert (result["train_seed"], primary["seed"], shift["seed"]) == (8264850, 8264851, 8264852)
assert (result["train_games"], primary["games"], shift["games"]) == (256, 384, 384)
mean, (lower, upper) = primary["ranker_over_raw"]
result["decision"] = (
    "ADVANCE" if mean >= .01 and lower > 0 and primary["ranker_over_greedy"][0] > 0
    and shift["ranker_over_raw"][0] >= 0 else "STOP" if upper < .01 else "INCONCLUSIVE"
)
print(json.dumps(result, indent=2))
PY
mv "$D/VERDICT.json.incoming" "$D/VERDICT.json"
date -u +%FT%TZ > "$D/FINISHED"
printf 'COMPLETE\n' > "$D/STATUS"
