#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$1" && pwd)
O=$(dirname "$D")
N=$(dirname "$O")
T=$N/dense-tera-20261206
P=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
PY=$G/.venv/bin/python
focal=$P/nets/g9q-cd-2035.04M.pt
current=$T/parent/ckpt_03935015913.pt
older=$P/nets/g9q-cd-1355.04M.pt
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/turn5-ranker-repair.XXXXXX")
printf '%s\n' "$scratch" > "$D/SCRATCH"
trap 'rc=$?; if ((rc)); then printf "FAILED exit %s\n" "$rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
cd "$D"
date -u +%FT%TZ > STARTED
printf 'PREFLIGHT\n' > STATUS
sha256sum --check REGISTRATION.sha256
printf '%s  %s\n' 9d25ecd07ea7a5360ff9f9688c76d5d95d494ed840faef6605830238657f152f "$O/primary-failed.jsonl.gz" | sha256sum --check
cd "$D/code"
export PYTHONPATH="$PWD/src:$PWD" PORYGON_PS="$P/ps-2026-11" PORYGON_NODE="$G/.node/bin/node"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PORYGON_NODE" scripts/netv2_early_turn/test_root_trap.js
printf 'replay\n' > "$D/STATUS"
"$PY" - "$D" "$scratch" "$focal" "$current" <<'PY'
import sys
from pathlib import Path
from scripts.netv2_early_turn import pilot
d,s,focal,current=sys.argv[1:]
src=Path(pilot.__file__)
code=src.read_text()
for old,new in (
    ("chunks(list(range(args.games)), args.batch)", "chunks(list(range(288, 320)), args.batch)"),
    ("for batch in chunks(branches, args.batch):",
     "branches = [b for b in branches if b['root'] == '314:5']\n    for batch in chunks(branches, args.batch):"),
):
    assert code.count(old)==1
    code=code.replace(old,new)
sys.argv=[str(src),"--headroom","--ranker-features","--focal",focal,"--opponent",current,
          "--seed","8264851","--games","384","--replicates","8","--batch","32","--out",f"{s}/replay.jsonl"]
exec(compile(code, str(src), "exec"), {"__name__":"__main__","__file__":str(src)})
PY
gzip -nc "$scratch/replay.jsonl" > "$D/replay.jsonl.gz"
"$PY" -m scripts.netv2_early_turn.recover_ranker_primary "$O/primary-failed.jsonl.gz" \
  "$scratch/replay.jsonl" "$scratch/primary.jsonl" > "$D/primary.audit.json"
gzip -nc "$scratch/primary.jsonl" > "$D/primary.jsonl.gz.incoming"
mv "$D/primary.jsonl.gz.incoming" "$D/primary.jsonl.gz"
printf 'shift\n' > "$D/STATUS"
"$PY" -m scripts.netv2_early_turn.pilot --headroom --ranker-features --focal "$focal" --opponent "$older" \
 --seed 8264852 --games 384 --replicates 8 --batch 32 --out "$scratch/shift.jsonl"
"$PY" -m scripts.netv2_early_turn.audit "$scratch/shift.jsonl" > "$D/shift.audit.json"
gzip -nc "$scratch/shift.jsonl" > "$D/shift.jsonl.gz.incoming"
mv "$D/shift.jsonl.gz.incoming" "$D/shift.jsonl.gz"
"$PY" -m scripts.netv2_early_turn.ranker "$O/train.jsonl.gz" \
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
