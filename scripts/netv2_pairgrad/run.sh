#!/usr/bin/env bash
# run.sh [WORKERS] : plays and measures the 64 pairs of blocks of PREREG.md on one T4, several workers side by side, at most five hours. Finished pairs stay, so it can be started again. No score is computed here.
# Run it from a copy of its own (the home disk is NFS: replacing a running script kills it).
set -uo pipefail; ulimit -Su hard; P=${P_HOME:-/homes/fr1226/porygon-runs/pairgrad}; N=${1:-5}; G=/vol/bitbucket/fr1226/gloria; S=/vol/bitbucket/fr1226/porygon-ws-netv2/council/sight-20261220; PY=${P_PY:-$G/.venv/bin/python}
say() { echo "$(date -u +%FT%TZ) pairgrad ($(hostname -s)): $*" | tee -a "$P/STATUS"; }
exec 9> "$P/lock"; flock -n 9 || { echo "already runs"; exit 1; }
(cd "$P" && sha256sum --check --quiet REGISTRATION.sha256) || { say "STOPPED: the program or the network is not the registered one"; exit 1; }
export PYTHONPATH=$P/code/src:$P/code PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
have() { ls "$P"/out/pair-0[0-6][0-9].npz 2>/dev/null | wc -l; }
mkdir -p "$P/out" "$P/logs"; cd "$P/code" || exit 1; end=$(($(date +%s) + ${P_SECONDS:-18000})); say "starts with $(have) of 64, $N workers"
for try in 1 2 3; do
  for w in $(seq 0 $((N - 1))); do
    timeout $((end - $(date +%s) > 60 ? end - $(date +%s) : 1)) "$PY" -m scripts.netv2_pairgrad.screen --net "$P/net.pt" --pool "$S/sight/pool" --pair $(seq "$w" "$N" 63) --out "$P/out" >> "$P/logs/worker-$w.txt" 2>&1 9>&- & sleep 3
  done; wait; [ "$(have)" -lt 64 ] || break; say "try $try: $(have) of 64"; [ "$(date +%s)" -lt "$end" ] || break
done
[ "$(have)" = 64 ] && say "COMPLETE" || { say "STOPPED: $(have) of 64: $(tail -qn 1 "$P"/logs/worker-*.txt | tail -n 1 | cut -c1-200)"; exit 1; }
