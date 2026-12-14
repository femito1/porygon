#!/usr/bin/env bash
source "$(dirname "$1")/common.sh"
pool=$N/runs/r1/20261214-112815-1581594/G9q/pool
for c in 01137522077 02837535237 04512504092; do cp "$pool/$c.pt" "$S/"; done
m="scripts.netv2_early_turn.snapshot_policy_match"
"$PY" -m $m "$S/smoke.jsonl" --focal focal.pt --checkpoint 01137522077.pt --pairs 8 --batch 16 --seed 8264920 --identity-check
"$PY" -m $m "$S/smoke.jsonl" --audit --pairs 8 --seed 8264920 --identity-check > "$D/SMOKE.json"
rm -f "$S"/packed-*.pt
"$PY" -m $m "$S/primary.jsonl" --focal focal.pt --checkpoint 01137522077.pt --checkpoint 02837535237.pt --checkpoint 04512504092.pt --pairs 128 --seed 8264921
tar -czf "$D/RAW.tar.gz.incoming" smoke.jsonl primary.jsonl; mv "$D/RAW.tar.gz.incoming" "$D/RAW.tar.gz"
"$PY" -m $m "$S/primary.jsonl" --audit --pairs 128 --seed 8264921 > "$D/VERDICT.json"
fin
