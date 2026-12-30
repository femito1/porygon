#!/usr/bin/env bash
# run.sh [WORKERS] : the first number of PREREG.md on one T4, several workers side by side, at most three hours: 32 parts of games to learn from, the predictor, 64 pairs of blocks. What is finished stays, so it can be started again. No score is computed here.
# Run it from a copy of its own (the home disk is NFS: replacing a running script kills it).
set -uo pipefail; ulimit -Su hard; P=${P_HOME:-/homes/fr1226/porygon-runs/foresee}; N=${1:-5}; G=/vol/bitbucket/fr1226/gloria; S=/vol/bitbucket/fr1226/porygon-ws-netv2/council/sight-20261220; PY=${P_PY:-$G/.venv/bin/python}
say() { echo "$(date -u +%FT%TZ) foresee ($(hostname -s)): $*" | tee -a "$P/STATUS"; }
exec 9> "$P/lock"; flock -n 9 || { echo "already runs"; exit 1; }
[ ! -e "$P/COMPLETE" ] || { echo "done already"; exit 0; }
(cd "$P" && sha256sum --check --quiet REGISTRATION.sha256) || { say "STOPPED: the program or the network is not the registered one"; exit 1; }
near=${P_NEAR:-/tmp}/foresee-${SLURM_JOB_ID:-0}; mkdir -p "$near" "$P/out" "$P/logs"; trap 'rm -rf "$near"' EXIT; trap 'exit 143' TERM INT  # the games to learn from (1.4 GB) stay in this machine's memory; if the job ends early they are played again, with the same seeds
export PYTHONPATH=$P/code/src:$P/code PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$P/code" || exit 1; end=$(($(date +%s) + ${P_SECONDS:-10800})); left() { local s=$((end - $(date +%s))); echo $((s > 1 ? s : 1)); }
all() { # WHAT FLAG LAST OUT : WORKERS side by side, up to three tries
  local try w; for try in 1 2 3; do
    for w in $(seq 0 $((N - 1))); do timeout "$(left)" "$PY" -m scripts.netv2_foresee.foresee "$1" --net "$P/net.pt" --pool "$S/sight/pool" "$2" $(seq "$w" "$N" "$3") --out "$4" >> "$P/logs/$1-$w.txt" 2>&1 9>&- & sleep 3; done; wait
    [ "$(ls "$4"/${2#--}-*[0-9].npz 2>/dev/null | wc -l)" = $(($3 + 1)) ] && return 0; [ "$(left)" -gt 1 ] || return 1; done; return 1; }
say "starts, $N workers"
if [ ! -e "$P/out/B.pt" ]; then
  all games --part 31 "$near" || { say "STOPPED: $(ls "$near"/part-*[0-9].npz 2>/dev/null | wc -l) of 32 parts of games: $(tail -qn 1 "$P"/logs/games-*.txt | tail -n 1 | cut -c1-200)"; exit 1; }
  timeout "$(left)" "$PY" -m scripts.netv2_foresee.foresee fit --out "$near" >> "$P/logs/fit.txt" 2>&1 && cp "$near/B.pt" "$P/out/B.tmp" && mv "$P/out/B.tmp" "$P/out/B.pt" || { say "STOPPED: the predictor: $(tail -n 1 "$P/logs/fit.txt" | cut -c1-200)"; exit 1; }
  say "predictor fitted, $(sha256sum "$P/out/B.pt" | cut -c1-16)"; rm -f "$near"/part-*.npz
fi
all screen --pair 63 "$P/out" && { touch "$P/COMPLETE"; say "COMPLETE"; } || { say "STOPPED: $(ls "$P"/out/pair-*[0-9].npz 2>/dev/null | wc -l) of 64 pairs: $(tail -qn 1 "$P"/logs/screen-*.txt | tail -n 1 | cut -c1-200)"; exit 1; }
