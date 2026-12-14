#!/usr/bin/env bash
# Cooled branches that passed their panel against Foul Play at a fixed 200,000 iterations (PREREG.md).
source "$(dirname "$1")/common.sh"
root=$(dirname "$D"); Q=$B/porygon-ws-wsp/fpcal; GAMES=1008; SEED=8274960
md5sum -c - <<M
82a207a60ffc896bf1f7643600df1a77  $Q/code/fp9_iters.sbatch
a1ff4886f5dc67720e4a421cd5659327  $Q/code/fp_iters_check.py
f9c32cdf9b597f73781b1beae280291a  $Q/code/fp_fixed_iters.py
M
echo WAITING > "$D/STATUS"
for lane in cd4955 cdp4; do until grep -qE '^(COMPLETE|FAILED)' "$root/$lane/STATUS"; do sleep 60; done; done
passed() { [ -f "$1" ] && "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["candidate_score_95"]["interval"][0] <= 0.5)' "$1"; }
newest() { ls -td "$Q"/runs/foulplay-net-*-"$SLURM_JOB_ID"-200000 2>/dev/null | head -1 || true; }
play() {  # NAME NET
  [ -f "$D/$1.txt" ] && return; local try prev out games
  for try in 1 2; do
    echo "PLAYING $1 (try $try)" > "$D/STATUS"; prev=$(newest)
    (cd "$N" && env -u PYTHONPATH TMPDIR="$S" SLURM_SUBMIT_DIR="$N" bash "$Q/code/fp9_iters.sbatch" "$2" "$GAMES" --gen 9 \
       --seed "$SEED" --k 6 --fp-iters 200000 --temperature 0.5) > "$S/$1-$try.log" 2>&1 < /dev/null || true
    tail -60 "$S/$1-$try.log" > "$D/$1-$try.log"
    out=$(newest); [ "$out" != "$prev" ] || { echo "no run directory" >&2; return 1; }
    echo "$out" > "$D/$1.dir"; games=0; [ ! -f "$out/results.jsonl" ] || games=$(wc -l < "$out/results.jsonl")
    [ "$games" = 0 ] || break  # only a start-up failure without games is replayed
  done
  [ ! -e "$out/ITERS_MISMATCH" ] && [ -e "$out/ITERS_OK" ] && grep -q % "$out/result.txt"
  cp "$out/result.txt" "$D/$1.txt"; gzip -c "$out/results.jsonl" > "$D/$1-results.jsonl.gz"; gzip -c "$out/battles.jsonl" > "$D/$1-battles.jsonl.gz"
  cp "$out/ITERS_OK" "$D/$1-ITERS_OK"; cp "$out/manifest.txt" "$D/$1-manifest.txt"
}
: > "$D/QUALIFIED"
if passed "$root/cd4955/promotion.json"; then echo g9q >> "$D/QUALIFIED"; play g9q "$root/cd4955/cooled.pt"; fi
if passed "$root/cdp4/reference.json"; then echo p4 >> "$D/QUALIFIED"; play p4 "$root/cdp4/cooled.pt"; fi
fin
