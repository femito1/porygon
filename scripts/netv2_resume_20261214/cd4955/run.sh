#!/usr/bin/env bash
# Cooled G9q branch from 4,955,029,900 on the data host's A16, then two fixed-size panels (PREREG.md).
D0=$1; source "$(dirname "$1")/common.sh"
R=$N/runs/r1/20261214-112815-1581594/G9q; STEP0=4955029900
echo PREPARE > "$D/STATUS"
ck=$D/branch-point-04955029900.pt; [ -f "$ck" ] || cp -p "$R/checkpoints/ckpt_04955029900.pt" "$ck"
echo "167b6fba474ef964d7d1b3a4031089f8ae6654cfd9e73316ecd0259a76da2dec  $ck" | sha256sum -c -
cp "$N/runs/g9q-cd3915/final/03920063801.pt" "$S/cd3920.pt"
[ "$(md5sum < "$S/cd3920.pt" | cut -c1-8)" = e97b48fb ]
run=$S/branch; pool=$D/pool; mkdir -p "$run"
if [ ! -d "$pool" ]; then  # hard links to the mirrored snapshots up to the branch point; new snapshots stay in here
  mkdir -p "$pool.tmp/frozen"
  for f in "$R"/pool/*.pt; do n=$(basename "$f" .pt); ((10#$n <= STEP0)) && ln "$f" "$pool.tmp/"; done
  ln "$R"/pool/frozen/*.pt "$pool.tmp/frozen/"; mv "$pool.tmp" "$pool"
fi
echo "pool $(ls "$pool"/*.pt | wc -l) frozen $(ls "$pool"/frozen/*.pt | wc -l)" | tee "$D/POOL"
"$PY" - "$D" "$run" "$pool" "$ck" "$STEP0" <<'PY'
import json, sys
d, run, pool, ck, s = *sys.argv[1:5], int(sys.argv[5])
argv = open(f"{d}/trainer-argv.bin", "rb").read().decode().split("\0")[:-1]
argv = argv[argv.index("porygon.v2.train") + 1:]
argv += ["--run-dir", run, "--pool-dir", pool, "--resume", ck, "--cooldown-start", str(s), "--total-steps", str(s + 5_000_000),
         "--final-lr-frac", "0.1", "--guard-entropy-min", "0.35", "--fastenv-workers", "6", "--snapshot-cache", "40",
         "--eval-battles", "0", "--max-hours", "14"]
json.dump(argv, open(f"{d}/BRANCH-ARGV.json", "w"), indent=0)
open(f"{run}/argv", "w").write("\0".join(argv) + "\0")
PY
mapfile -d '' -t A < "$run/argv"
"$N/bin/py-src-24c633f" - "$D/BRANCH-ARGV.json" <<'PY'
import json, sys
import porygon.v2.train as t
from pathlib import Path
a = t.parse_args(json.load(open(sys.argv[1])))
assert (a.cooldown_start, a.total_steps, a.lr, a.final_lr_frac, a.n_epochs, a.batch_size) == (4955029900, 4960029900, 7e-5, 0.1, 3, 4096)
assert a.no_bf16 and a.no_overlap and a.eval_battles == 0 and a.fastenv_workers == 6 and a.snapshot_cache == 40
assert all(Path(p).exists() for p in [a.resume, a.pool_dir, a.kl_anchor, *a.frozen])
print("trainer", t.__file__, "args ok")
PY
echo WAITING > "$D/STATUS"
root=$(dirname "$D"); until grep -qE '^(COMPLETE|FAILED)' "$root/bf16/STATUS"; do sleep 60; done
if [ ! -f "$D/cooled.pt" ]; then
  echo COOLDOWN > "$D/STATUS"
  (while sleep 300; do cp "$run/train.log" "$D/branch-train.log"; done) & logs=$!
  TORCHINDUCTOR_CACHE_DIR=$S/inductor "$N/bin/py-src-24c633f" -u -m porygon.v2.train "${A[@]}" > "$run/stdout.log" 2>&1 || { tail -40 "$run/stdout.log" > "$D/branch.error"; exit 1; }
  kill $logs; cp "$run/train.log" "$D/branch-train.log"
  test ! -e "$run/GUARD_TRIPPED"
  end=$(grep 'saved final_model.pt at' "$run/train.log" | tail -1 | grep -oE '[0-9,]+ steps' | tr -dc 0-9)
  ((end >= STEP0 + 5000000)); echo "$end" > "$D/COOLED-STEPS"
  cp "$run/final_model.pt" "$D/cooled.pt.tmp"; mv "$D/cooled.pt.tmp" "$D/cooled.pt"; chmod a-w "$D/cooled.pt"
fi
(cd "$D" && sha256sum cooled.pt > COOLED.sha256); cp "$D/cooled.pt" "$S/"
export PYTHONPATH="$S/src:$S"
panel() {  # NAME OPPONENT SEED
  [ -f "$D/$1.json" ] && return; echo "PANEL $1" > "$D/STATUS"
  "$PY" scripts/wsp/spd_h2h.py run --a "v2:$S/cooled.pt,t=0.5" --b "v2:$2,t=0.5" --pairs 2048 --seed "$3" \
    --format gen9randombattle --out "$S/$1" --workers 6 --battles 32 --device cuda --progress 60 > "$S/$1.log"
  gzip -c "$S/$1/shard-0000.jsonl" > "$D/$1.jsonl.gz"
  "$PY" - "$S/$1/shard-0000.jsonl" > "$D/$1.json.tmp" <<'PY'
import json, sys
from pathlib import Path
from scripts.netv2_early_turn.checkpoint_screen import load, measure
m = measure(load(Path(sys.argv[1]), 2048)); m.pop("candidate_score_above_gate")
print(json.dumps(m, indent=2))
PY
  mv "$D/$1.json.tmp" "$D/$1.json"
}
panel promotion "$S/focal.pt" 8264930
panel progress "$S/cd3920.pt" 8264931
fin
