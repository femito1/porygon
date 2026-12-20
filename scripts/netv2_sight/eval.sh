#!/usr/bin/env bash
# eval.sh CONTRAST : play one registered contrast of PREREG.md to its full 40,000 pairs, then score it once. Finished shards are kept, so it can be re-run.
#   calib  main run's snapshot nearest 5.449B vs BLIND-64 (seed 9122003)     look1  SIGHT+64M vs BLIND-64 (9122001)
#   hidden P1's E vs itself with its own types hidden (9122004, diagnostic)
#   look2a SIGHT vs BLIND, both +300M and cooled   look2b-sight / look2b-blind  each vs the newest G9P4 (all 9122002)
# Only in an allocation that trains nothing. Voids above 1% make the contrast void: no score is printed.
set -uo pipefail
W=${SIGHT_W:-/vol/bitbucket/fr1226/porygon-ws-netv2}; D=$W/council/sight-20261220; H=$W/council/p1-tera/h2h; G=/vol/bitbucket/fr1226/gloria
PY=${SIGHT_PY:-$G/.venv/bin/python}; C=$1; NSH=${SIGHT_NSH:-100}; SP=${SIGHT_SP:-400}; PAR=${SIGHT_PAR:-3}; WORKERS=${SIGHT_WORKERS:-5}
O=$D/eval/$C; mkdir -p "$O/shards"; B64=$W/council/rare-20261218/arms/control/final.pt; run=$H/spd_h2h_tera.py; sfx=""
say() { echo "$(date -u +%FT%TZ) $C: $*" | tee -a "$D/eval/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
case $C in
  calib) A=$W/runs/r1/20261217-091316-1584278/G9q/checkpoints/ckpt_05450042276.pt; B=$B64; SEED=9122003;;
  look1) A=$D/sight-064.pt; B=$B64; SEED=9122001;;
  hidden) A=$(cut -d' ' -f1 "$W/council/p1-tera/E/FINAL"); B=$A; SEED=9122004; sfx=",sight=off"; run=$D/h2h_hidden.py;;
  look2a) A=$D/sight-cd.pt; B=$D/blind-cd.pt; SEED=9122002;;
  look2b-sight|look2b-blind) A=$D/${C#look2b-}-cd.pt; B=$D/g9p4.pt; SEED=9122002;;
  *) echo "unknown contrast $C" >&2; exit 2;;
esac
[ "$(md5sum < "$H/spd_h2h_tera.py" | cut -c1-8)" = 669386f3 ] && [ "$(md5sum < "$H/spd_host.js" | cut -c1-8)" = d1b10ac2 ] || die "the match code is not the pinned one"
[ -f "$A" ] && [ -f "$B" ] || die "a network is missing"
nets="$(sha256sum "$A" | cut -c1-16) $(sha256sum "$B" | cut -c1-16) $SEED $NSH $SP"
[ -e "$O/NETS" ] || echo "$nets" > "$O/NETS"; [ "$(cat "$O/NETS")" = "$nets" ] || die "networks or seed changed since the first shard"
export H2H_DIR=$H SPD_FASTENV_JS=$W/tree-2e03cc6/fastenv/js PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1
one() {
  local f; f=$O/shards/shard-$(printf %04d "$1").jsonl; [ ! -f "$f" ] || return 0
  "$PY" "$run" run --a "v2:$A,temperature=0.5" --b "v2:$B,temperature=0.5$sfx" --pairs "$SP" --shard "$1" --seed "$SEED" --out "$O/shards" --format gen9randombattle \
    --workers "$WORKERS" --v2-src "$W/tree-2e03cc6/src" --device cuda --progress 0 --overwrite > "$O/shard-$1.log" 2>&1
}
say "start, $(ls "$O/shards" | grep -c '^shard-[0-9]*\.jsonl$') of $NSH shards done"
for try in 1 2 3; do
  for j in $(seq 0 $((NSH - 1))); do while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n || true; done; one "$j" & done; wait
  n=$(ls "$O/shards" | grep -c '^shard-[0-9]*\.jsonl$'); [ "$n" -lt "$NSH" ] || break; say "try $try: $n of $NSH shards"
done
[ "$n" -eq "$NSH" ] || die "only $n of $NSH shards after three tries"
"$PY" - "$O/shards" $((NSH * SP)) > "$O/RESULT.tmp" <<'P' || die "scoring failed: $(tail -1 "$O/RESULT.tmp")"
import glob, json, math, sys
r = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/shard-*.jsonl")) if not f.endswith(".part.jsonl") for l in open(f)]
n = int(sys.argv[2]); assert len(r) == n and {x["pair"] for x in r} == set(range(n)), "pairs missing or double"
v = sum(g["void"] for x in r for g in x["games"])
if v > 0.01 * 2 * n: print(f"VOID {v} of {2 * n} games: replay on new seeds"); sys.exit(0)
s = [x["score"] for x in r]; m = sum(s) / n; h = 1.96 * math.sqrt(sum((x - m) ** 2 for x in s) / (n - 1) / n)
print(f"A {100 * m:.2f} [{100 * (m - h):.2f}, {100 * (m + h):.2f}] {n} pairs, {v} void games")
P
mv "$O/RESULT.tmp" "$O/RESULT.txt"; say "scored, see RESULT.txt"
