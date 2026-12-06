#!/usr/bin/env bash
# Submitted held; the completed training stage releases this fixed-n primary test.
#SBATCH --job-name=ws-netv2-dtt-h2h
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/dense-tera-20261206
PRESHA=${1:?expected prereg SHA256}
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
EVAL=$D/evaluation
mkdir -p "$EVAL"
exec 9> "$EVAL/.lock"
flock -n 9 || exit 1
[[ ! -e $EVAL/VERDICT.json ]]
cd "$D"
fail() { rc=$?; if ((rc)); then printf 'FAILED exit=%s\n' "$rc" > "$EVAL/FAILED"; fi; }
trap fail EXIT
printf '%s  %s\n' "$PRESHA" "$D/PREREG.txt" | sha256sum --check > "$EVAL/prereg-check.log"
[[ -s $D/ARMS_DONE && ! -e $D/FAILED ]]
sha256sum --check "$D/CODE.sha256" > "$EVAL/code-check.log"
sha256sum --check "$D/PS_BUILD.sha256" > "$EVAL/ps-check.log"
for file in CODE.sha256 PS_BUILD.sha256 PREREG.txt E/FINAL C/FINAL; do sha256sum "$D/$file"; done > "$EVAL/PROVENANCE.new"
if [[ -e $EVAL/PROVENANCE ]]; then
  cmp "$EVAL/PROVENANCE" "$EVAL/PROVENANCE.new"
else
  mv "$EVAL/PROVENANCE.new" "$EVAL/PROVENANCE"
fi
export PYTHONPATH=$D/code/src
export SPD_FASTENV_JS=$D/code/fastenv/js
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node
export OMP_NUM_THREADS=1
H=$D/code/scripts/wsp/spd_h2h.py
AUDIT=$D/code/scripts/netv2_dense_tera/audit_h2h.py
for arm in E C; do
  read -r path steps sha < "$D/$arm/FINAL"
  [[ $steps =~ ^[0-9]+$ && $steps -ge 4040015913 && ! -w $path ]]
  printf '%s  %s\n' "$sha" "$path" | sha256sum --check >> "$EVAL/model-check.log"
  grep -Fx "$path $steps $sha" "$D/ARMS_DONE" > /dev/null
  "$PY" - "$path" "$steps" "$arm" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert ck["counters"]["steps"] == int(sys.argv[2])
assert ck["args"].get("dense_tera_targets", False) is (sys.argv[3] == "E")
assert ck["gen"] == 9
assert all(torch.isfinite(v).all() for v in ck["state_dict"].values() if v.is_floating_point())
PY
  if [[ $arm = E ]]; then A="v2:$path,temperature=0.5"; else B="v2:$path,temperature=0.5"; fi
done
exp_of() { "$PY" -c 'import runpy,sys; m=runpy.run_path(sys.argv[1]); print(m["exp_id"](sys.argv[2],sys.argv[3],"gen9randombattle",int(sys.argv[4])))' "$H" "$A" "$B" "$1"; }
run_shard() {
  local count=$1 shard=$2 seed=$3 dest=$4 stem fingerprint
  stem=$dest/shard-$(printf '%04d' "$shard")
  fingerprint=$(exp_of "$seed")
  sha256sum --check "$D/PS_BUILD.sha256" > "$EVAL/ps-check-$shard.log"
  if [[ -f $stem.jsonl ]]; then
    "$PY" "$AUDIT" "$stem.jsonl" --expected-pairs "$count" --first-pair "$((shard * count))" --exp "$fingerprint" --seed "$seed" > "$stem.audit.json"
    return
  fi
  # Preserve interrupted output; no outcome-dependent skipping or denominator changes.
  for suffix in part.jsonl meta.json; do
    if [[ -e $stem.$suffix ]]; then mv "$stem.$suffix" "$stem.$suffix.interrupted-${SLURM_JOB_ID:?}"; fi
  done
  "$PY" "$H" run --a "$A" --b "$B" --pairs "$count" --shard "$shard" --seed "$seed" \
    --format gen9randombattle --workers 5 --device cuda --v2-src "$D/code/src" \
    --out "$dest" > "$EVAL/run-$seed-$shard-${SLURM_JOB_ID:?}.log" 2>&1
  "$PY" "$AUDIT" "$stem.jsonl" --expected-pairs "$count" --first-pair "$((shard * count))" --exp "$fingerprint" --seed "$seed" > "$stem.audit.json"
}
printf 'SMOKE\n' > "$EVAL/STATUS"
run_shard 2 0 8263705 "$EVAL/smoke"
printf 'PRIMARY\n' > "$EVAL/STATUS"
for shard in $(seq 0 19); do
  run_shard 400 "$shard" 8263706 "$EVAL/shards"
done
"$PY" "$AUDIT" "$EVAL"/shards/shard-*.jsonl --expected-pairs 8000 --exp "$(exp_of 8263706)" --seed 8263706 > "$EVAL/AUDIT.json"
"$PY" - "$EVAL" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); a = json.loads((p/"AUDIT.json").read_text())
assert a["status"] == "COMPLETE" and a["complete_pairs"] == 8000
lo = a["pair_mean_ci95"][0]
decision = "GO-VALIDATE" if lo > .505 else "REPLICATE" if lo > .5 else "PARK"
(p/"VERDICT.json").write_text(json.dumps(dict(decision=decision, primary=a,
    interpretation="Primary raw-network contrast only; no deployment or world-best claim"), indent=2)+"\n")
PY
printf 'COMPLETE\n' > "$EVAL/STATUS"
