#!/usr/bin/env bash
# Cooled branches that passed their panel, and the incumbent on the same teams, against Foul Play at a fixed 200,000
# iterations; then the deployment decision (PREREG.md, verdicts by ../fp_verdict.py).
source "$(dirname "$1")/common.sh"; root=$(dirname "$D"); source "$root/lanes.sh"
Q=$B/porygon-ws-wsp/fpcal; PAIRS=504; SEED=8274960
md5sum -c - <<M
82a207a60ffc896bf1f7643600df1a77  $Q/code/fp9_iters.sbatch
a1ff4886f5dc67720e4a421cd5659327  $Q/code/fp_iters_check.py
f9c32cdf9b597f73781b1beae280291a  $Q/code/fp_fixed_iters.py
M
cp "$root/fp_verdict.py" "$root/audit_fixed_benchmark.py" "$S/"
verdict() { "$PY" "$S/fp_verdict.py" "$@"; }
runs() { find "$Q/runs" -maxdepth 1 -name "foulplay-net-*-$SLURM_JOB_ID-200000" | sort; }
echo WAITING > "$D/STATUS"
wait_lane cd4955; wait_lane cdp4
play() {  # NAME NET: always leaves ARM-NAME.json (valid or void) unless the machinery itself fails
  local sha try out finished; sha=$(sha256sum < "$2" | cut -d' ' -f1)
  if [ -f "$D/ARM-$1.json" ]; then [ "$(cat "$D/ARM-$1.network")" = "$sha" ]; return; fi
  echo "$sha" > "$D/ARM-$1.network"
  for try in 1 2; do
    echo "PLAYING $1 (try $try)" > "$D/STATUS"; runs > "$S/before"
    (cd "$N" && env -u PYTHONPATH TMPDIR="$S" SLURM_SUBMIT_DIR="$N" bash "$Q/code/fp9_iters.sbatch" "$2" $((2 * PAIRS)) --gen 9 \
       --seed "$SEED" --k 6 --fp-iters 200000 --temperature 0.5) > "$S/$1-$try.log" 2>&1 < /dev/null && rc=0 || rc=$?
    { echo "launcher exit $rc"; tail -n 60 "$S/$1-$try.log"; } > "$D/$1-$try.log"
    out=$(runs | comm -13 "$S/before" -); finished=0
    [ "$(grep -c . <<< "$out")" -le 1 ] || { echo "several new run directories" >&2; return 1; }
    if [ -n "$out" ] && [ -s "$out/battles.jsonl" ]; then finished=$(wc -l < "$out/battles.jsonl"); fi
    ((finished == 0)) || break  # only a start in which no battle finished is replayed, once, with the same seed
  done
  if ((finished == 0)); then
    echo '{"valid": false, "problems": ["no battle finished in two starts"], "pairs": 0, "score": null, "interval_95": null, "pair_scores": {}, "teams": {}}' > "$D/ARM-$1.json"; return
  fi
  echo "$out" > "$D/$1.dir"
  tar -czf "$D/$1-evidence.tar.gz.tmp" -C "$out" $(cd "$out" && ls battles.jsonl results.jsonl result.txt manifest.txt ITERS_* 2>/dev/null)
  mv "$D/$1-evidence.tar.gz.tmp" "$D/$1-evidence.tar.gz"
  verdict arm "$out" "$PAIRS" > "$D/ARM-$1.json.tmp"; mv "$D/ARM-$1.json.tmp" "$D/ARM-$1.json"
}
verdict qualified "$root" | tee "$D/QUALIFIED.json"
ready() { "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))[sys.argv[2]] is not True)' "$D/QUALIFIED.json" "$1"; }
any=0
if ready g9q; then (cd "$root/cd4955" && sha256sum -c COOLED.sha256); play g9q "$root/cd4955/cooled.pt"; any=1; fi
if ready p4; then (cd "$root/cdp4" && sha256sum -c COOLED.sha256); play p4 "$root/cdp4/cooled.pt"; any=1; fi
if ((any)); then play reference "$S/focal.pt"; fi
verdict decide "$D" "$root" > "$D/DECISION.json.tmp"; mv "$D/DECISION.json.tmp" "$D/DECISION.json"
fin
