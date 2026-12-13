set -euo pipefail
D=$1
N=/vol/bitbucket/fr1226/porygon-ws-netv2/council
T=$N/dense-tera-20261206
L=$N/turn5-la2-20261209
P=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
PY=$G/.venv/bin/python
focal=$P/nets/g9q-cd-2035.04M.pt
opponent=$T/parent/ckpt_03935015913.pt
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/turn5-mixed.XXXXXX")
printf '%s\n' "$scratch" > "$D/SCRATCH"
trap 'rc=$?; if ((rc)); then printf "FAILED exit %s\n" "$rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
cd "$D"
date -u +%FT%TZ > STARTED
printf 'PREFLIGHT\n' > STATUS
{
    sha256sum --strict --check REGISTRATION.sha256
    (cd "$L/gate-code" && sha256sum --strict --check "$P/council/early-search-fp-primary-gpu-gate-20261207/INPUTS.sha256")
    (cd "$T" && sha256sum --strict --check CODE.sha256 && sha256sum --strict --check PS_BUILD.sha256)
    printf '%s  %s\n' \
      de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6 "$focal" \
      ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3 "$opponent" |
        sha256sum --strict --check
} > preflight.log
cd "$D/code"
export PYTHONPATH="$G/.engine-gen9:$PWD/src:$PWD" PORYGON_GEN=9 PORYGON_PS="$P/ps-2026-11"
export PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() {
    local label=$1 seed=$2 games=$3 reps=$4 batch=$5
    printf '%s\n' "$label" > "$D/STATUS"
    "$PY" -m scripts.netv2_early_turn.pilot --mixed-lookahead --leaf-device cuda --focal "$focal" --opponent "$opponent" \
        --seed "$seed" --games "$games" --replicates "$reps" --batch "$batch" --out "$scratch/$label.jsonl"
    "$PY" -m scripts.netv2_early_turn.audit "$scratch/$label.jsonl" > "$scratch/$label.audit.json"
    cp "$scratch/$label.audit.json" "$D/$label.audit.json"
    gzip -nc "$scratch/$label.jsonl" > "$D/$label.jsonl.gz.incoming"
    mv "$D/$label.jsonl.gz.incoming" "$D/$label.jsonl.gz"
}
run smoke 8264879 32 4 16
"$PY" -c 'import json,sys; a=json.load(open(sys.argv[1])); c=a["by_turn"]["5"]["counts"]; assert a["original_games"]==32 and c["changed_replicates"]>0 and c["fallbacks"]==0' "$scratch/smoke.audit.json"
run primary 8264880 600 8 32
"$PY" - "$scratch/primary.audit.json" "$scratch/primary.jsonl" > "$D/VERDICT.json.incoming" <<'PY'
import json,sys
with open(sys.argv[2]) as f:
    c=json.loads(f.readline())
assert (c["proposal"],c["seed"],c["games"],c["replicates"])==("mixed-lookahead",8264880,600,8)
with open(sys.argv[1]) as f:
    a=json.load(f)
v=a["by_turn"]["5"]
counts=v["counts"]
eligible=counts.get("same_action",0)+counts.get("changed_roots",0)
assert eligible and counts.get("fallbacks",0)/eligible<=.02
m=v["alternate_minus_baseline"]
lo,hi=v["normal_ci95"]
decision="ADVANCE" if m>=.005 and lo>0 else "STOP" if hi<.005 else "INCONCLUSIVE"
print(json.dumps({"decision":decision,"audit":a},indent=2))
PY
mv "$D/VERDICT.json.incoming" "$D/VERDICT.json"
date -u +%FT%TZ > "$D/FINISHED"
printf 'COMPLETE\n' > "$D/STATUS"
