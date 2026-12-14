#!/usr/bin/env bash
source "$(dirname "$1")/common.sh"
"$PY" -m scripts.netv2_early_turn.tempo_rescue --tera-option --seed 8264916 --games 768 --replicates 8 \
    --focal "$S/focal.pt" --opponent "$S/g9q-605.pt" --out "$S/tera-option.jsonl"
tar -czf "$D/RAW.tar.gz.incoming" tera-option.jsonl; mv "$D/RAW.tar.gz.incoming" "$D/RAW.tar.gz"
"$PY" -m scripts.netv2_early_turn.tempo_rescue --audit "$S/tera-option.jsonl" > "$D/VERDICT.json"
fin
