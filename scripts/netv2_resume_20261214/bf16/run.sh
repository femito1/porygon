#!/usr/bin/env bash
source "$(dirname "$1")/common.sh"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv > "$D/GPU"
export TORCHINDUCTOR_CACHE_DIR=$S/inductor TRITON_CACHE_DIR=$S/triton
train() {  # NAME UPDATES [flags]
  local name=$1 up=$2; shift 2; mkdir -p "$S/$name"
  echo "RUNNING $name" > "$D/STATUS"; uptime >> "$D/LOAD"
  "$PY" -u -m porygon.v2.train --format gen9randombattle --resume "$S/focal.pt" --seed 8264925 \
    --collector fastenv --fastenv-workers 2 --fastenv-battles 48 --fastenv-pool-share 0.25 --pool-battles 1 \
    --frozen "$S/g9q-605.pt" --p-frozen 1 --p-baseline 0 --no-overlap --no-bf16 --compile \
    --rollout 40960 --n-epochs 3 --batch-size 4096 --micro-batch 2048 --lr 7e-5 --warmup-steps 0 --total-steps 7000000000 \
    --eval-battles 0 --max-updates "$up" --run-dir "$S/$name" "$@" > "$S/$name.stdout" 2>&1 || { tail -40 "$S/$name.stdout" > "$D/$name.error"; return 1; }
  cp "$S/$name/train.log" "$D/$name.log"; uptime >> "$D/LOAD"
}
train smoke 2 --bf16-learner-attention  # compiles the damage layer for both arms; excluded, runs at once
echo WAITING > "$D/STATUS"
root=$(dirname "$D")
while :; do  # timing needs the host to itself
  busy=0; for x in fpverify tera parity; do grep -qE '^(COMPLETE|FAILED)' "$root/$x/STATUS" || busy=1; done
  ((busy)) || break; sleep 30
done
train control 14
train treatment 14 --bf16-learner-attention
for a in control treatment; do sha256sum "$S/$a/final_model.pt"; done > "$D/FINAL.sha256"
fin
