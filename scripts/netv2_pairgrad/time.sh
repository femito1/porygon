#!/usr/bin/env bash
# time.sh [smoke] : the second number of PREREG.md, once, on a T4 that nothing else uses: the real trainer with SIGHT's network, opponents and settings (MAIN7085's cooldown on a T4, main7085/challenger.sh, with the main training's --opp-fast all and its number of simulator processes: all cores but two), pairs on and off by update. At most three hours; a cut run starts again from its beginning. No score here: `python -m scripts.netv2_pairgrad.timing.run --score OUT TIME.json`, once.
# smoke: four small updates in a folder of its own, only to see that everything runs; its times mean nothing.
# Run it from a copy of its own (the home disk is NFS: replacing a running script kills it).
set -uo pipefail; ulimit -Su hard; W=$(($(env -u OMP_NUM_THREADS nproc) - 2)); P=${P_HOME:-/homes/fr1226/porygon-runs/pairgrad}; B=/vol/bitbucket/fr1226/porygon-ws-netv2; S=$B/council/sight-20261220; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
[ "$W" -ge 4 ] || { echo "too few cores"; exit 1; }
[ "${1:-}" = smoke ] && { O=$P/smoke; export PAIR_UPDATES=4; SIZE="--rollout 8192"; } || { O=$P; SIZE="--rollout 40960"; }
say() { echo "$(date -u +%FT%TZ) pairtime ($(hostname -s)): $*" | tee -a "$O/STATUS"; }
mkdir -p "$O"; exec 9> "$O/lock-time"; flock -n 9 || { echo "already runs"; exit 1; }
[ "$O" != "$P" ] || (cd "$P" && sha256sum --check --quiet TIME-REGISTRATION.sha256) || { say "STOPPED: the program or the network is not the registered one"; exit 1; }
[ ! -e "$O/time-complete" ] || { echo "done already"; exit 0; }
near=/tmp/pairtime-${SLURM_JOB_ID:?}; trap 'rm -rf "$near"' EXIT; trap 'exit 143' TERM INT; mkdir -p "$near"
. $B/pkmnbot/common.sh; export PYTHONPATH=$P/code2/src:$P/code2 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node
cd "$P/code2" || exit 1
for try in 1 2; do rm -rf "${near:?}"/*; cp -rs "$S/sight/pool" "$near/pool" || { say "STOPPED: no opponents"; exit 1; }
  say "starts, $W simulator processes, $(find "$near/pool" -name '*.pt' | wc -l) opponents, $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
  timeout 10800 "$PY" -u -m scripts.netv2_pairgrad.timing.run "$O/time.json" --format gen9randombattle --collector fastenv --fastenv-workers $W --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24449-24449 \
    $SIZE --batch-size 4096 --micro-batch 1024 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
    --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap --seed 9147500 \
    --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
    --stacked-opp --snapshot-cache 96 --snapshot-cache-cpu 0 --snapshot-every 1000000000000 --checkpoint-every 1000000000000 --eval-every 1000000000000 --eval-battles 0 --grad-ratio-every 0 \
    --own-tera-visible --resume "$P/net.pt" --total-steps 1000000000000 --run-dir "$near/run" --pool-dir "$near/pool" > "$O/time.out" 2>&1 9>&-
  rc=$?; say "the trainer ended with $rc: $(grep -c '"on"' "$O/time.json" 2>/dev/null) updates"; [ $rc = 0 ] && { touch "$O/time-complete"; say "TIME COMPLETE"; exit 0; }; tail -n 3 "$O/time.out" | cut -c1-300 >> "$O/STATUS"
done; say "TIME STOPPED"; exit 1
