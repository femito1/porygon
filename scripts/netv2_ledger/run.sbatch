#!/usr/bin/env bash
#SBATCH --job-name=ws-ledger --partition=a40 --gres=gpu:1 --cpus-per-task=2 --mem=24G --time=10:00:00
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/ledger-20261214/job-%j.log
set -euo pipefail
ulimit -Su "$(ulimit -Hu)"
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/ledger-20261214
P=/vol/bitbucket/fr1226/porygon-ws-fastenv; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
trap 'rc=$?; ((rc)) && echo "FAILED exit $rc" > "$D/STATUS"' EXIT
# With no free job slot this also runs as a step of the data-host job: DEVICE=cpu bash run.sbatch
cd "$D"; sha256sum --check REGISTRATION.sha256; echo RUNNING > STATUS; nvidia-smi -L || true
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS="$P/ps-2026-11" PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/ledger.XXXX"); cp net.pt "$S/"; cd code
time "$PY" scripts/netv2_ledger/ledger.py --net "$S/net.pt" --seed 8266001 --games 4 --batch 4 --root-prob 0.2 --device "${DEVICE:-cuda}" --out "$S/smoke.jsonl"
"$PY" scripts/netv2_ledger/analyse.py "$S/smoke.jsonl" --boot 200 > "$D/SMOKE.json"
pids=()
for k in 0 1 2 3; do
  "$PY" scripts/netv2_ledger/ledger.py --net "$S/net.pt" --seed $((8266010 + k)) --games 128 --device "${DEVICE:-cuda}" --out "$S/s$k.jsonl" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
gzip -nk "$S"/s?.jsonl; cp "$S"/s?.jsonl.gz "$D/"
"$PY" scripts/netv2_ledger/analyse.py "$S"/s?.jsonl > "$D/VERDICT.json.tmp"; mv "$D/VERDICT.json.tmp" "$D/VERDICT.json"
echo COMPLETE > "$D/STATUS"
