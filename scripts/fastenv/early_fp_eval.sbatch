#!/usr/bin/env bash
#SBATCH --job-name=ws-fastenv-early-fp
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
D=${1:?experiment directory}
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
OUT=$D/primary
date -u +%FT%TZ > "$D/STARTED"
finish() {
  local rc=$?
  if ((rc)); then
    printf '%s exit=%s\n' "$(date -u +%FT%TZ)" "$rc" > "$D/FAILED"
    printf 'FAILED\n' > "$D/STATUS"
  fi
}
trap finish EXIT
ulimit -u "$(ulimit -Hu)"
[[ -s $D/SMOKE-PASS.json && ! -e $D/VERDICT.json && ! -e $OUT/manifest.txt ]]
[[ $(sha256sum < "$D/INPUTS.sha256" | cut -d' ' -f1) = "${2:?expected manifest digest}" ]]
sha256sum --check "$D/INPUTS.sha256" > "$D/input-check.log"
printf 'RUNNING\n' > "$D/STATUS"
NS_SNAPSHOT=1 NS_ROOT=/vol/bitbucket/fr1226/porygon-ws-fastenv \
  timeout --kill-after=30s 17h bash "$OUT/code/scripts/fastenv/netsearch_slot.sh" \
  "$OUT/plan.env" "$OUT" > "$D/slot.log" 2>&1
"$PY" "$OUT/code/scripts/fastenv/audit_early_fp.py" "$OUT" --pairs-per-block 100 --blocks 10 --through-turn 15 \
  > "$D/AUDIT.json"
"$PY" - "$D" <<'PY'
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
a = json.loads((d / "AUDIT.json").read_text())
assert a["status"] == "COMPLETE" and a["pairs_per_arm"] == 1000
lo, hi = a["ci95"]
decision = "IMPROVEMENT" if lo > 0 else "HARM" if hi < 0 else "INCONCLUSIVE"
p = d / "VERDICT.new.json"
p.write_text(json.dumps({"decision": decision, "audit": a}, indent=2) + "\n")
p.replace(d / "VERDICT.json")
p = d / "VERDICT.new.txt"
p.write_text(f"DECISION: {decision}; early minus raw {a['early_minus_raw']:+.2%}, "
             f"95% [{lo:+.2%}, {hi:+.2%}], 1000 matched pairs per arm\n")
p.replace(d / "VERDICT.txt")
PY
printf 'COMPLETE\n' > "$D/STATUS"
