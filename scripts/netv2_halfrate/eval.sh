#!/usr/bin/env bash
# eval.sh : the match of PREREG.md: the two cooled networks play each other directly (raw, temperature 0.5), 20,000 pairs of games with the same teams both ways round, scored once by score.py. Made from scripts/netv2_noaux/eval.sh.
# In shards with an even number halfrate is side A, in the others control. A shard counts only if it proves what it is (score.py shard); finished ones are kept, so it can be started again.
# More than 1% void games: played once more with the second seed. Unequal training time: the match is played, but there is no verdict (score.py says MATCHED DECISIONS ONLY).
set -uo pipefail; ulimit -Su hard 2>/dev/null
[ -n "${HR_REHEARSAL:-}${HR_TEST:-}" ] || for v in $(compgen -e HR_); do unset "$v"; done; unset PYTHONOPTIMIZE  # the real run takes no setting from outside; the checks are assertions
W=${HR_B:-/vol/bitbucket/fr1226/porygon-ws-netv2}; G=/vol/bitbucket/fr1226/gloria; H=${HR_MATCH:-$W/council/p1-tera/h2h}; D=${HR_DIR:-/homes/fr1226/porygon-runs/halfrate}; T=${HR_TREE:-/homes/fr1226/porygon-runs/halfrate/tree}
PY=${HR_PY:-$G/.venv/bin/python}; NSH=${HR_NSH:-50}; SP=${HR_SP:-400}; PAR=${HR_PAR:-3}; WORKERS=${HR_WORKERS:-3}
mkdir -p "$D/eval"; cd "$D" || exit 1; exec 8> "$D/eval/lock"; flock -n 8 || { echo "the match already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) match: $*" | tee -a "$D/eval/STATUS" "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
final() {  # final FILE : its text becomes the result, whole, or this fails
  local _; for _ in $(seq 1 30); do cp "$1" "$D/eval/RESULT.tmp" && cmp -s "$1" "$D/eval/RESULT.tmp" && mv "$D/eval/RESULT.tmp" "$D/eval/RESULT.txt" && cmp -s "$1" "$D/eval/RESULT.txt" && { say "$(cat "$D/eval/RESULT.txt")"; exit 0; }; sleep "${HR_AGAIN:-60}"; done
  die "the result could not be written"; }
[ ! -s "$D/eval/RESULT.txt" ] || exit 0
[ "$(md5sum < "$H/spd_h2h_tera.py" | cut -c1-8)" = "${HR_MD5:-669386f3}" ] && [ "$(md5sum < "$H/spd_host.js" | cut -c1-8)" = "${HR_MD5_JS:-d1b10ac2}" ] || die "the match code is not the pinned one"
[ -s "$D/CODE" ] && (cd "$T" && sha256sum -c --quiet "$D/CODE") || die "the code is not the checked one"
N1=$D/halfrate/cd/final.pt N2=$D/control/cd/final.pt; [ -s "$N1" ] && [ -s "$N2" ] && [ -s "$D/TIME" ] || die "a network or TIME is missing"
grep -qE '^(EQUAL TIME|NOT EQUAL TIME)' "$D/TIME" || die "TIME says nothing"
export H2H_DIR=$H SPD_FASTENV_JS=$T/fastenv/js PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ok() { [ -f "$D/eval/$1/shards/shard-$(printf %04d "$2").jsonl" ] && "$PY" "$T/scripts/netv2_halfrate/score.py" shard "$D/eval/$1/shards/shard-$(printf %04d "$2").jsonl" "$N1" "$N2" "$1" "$SP" 2> "$D/eval/$1/check-$2.txt"; }
one() { # SEED SHARD
  local o=$D/eval/$1 a=$N1 b=$N2; ! ok "$1" "$2" || return 0
  [ $(($2 % 2)) = 0 ] || { a=$N2; b=$N1; }
  "$PY" "$H/spd_h2h_tera.py" run --a "v2:$a,temperature=0.5" --b "v2:$b,temperature=0.5" --pairs "$SP" --shard "$2" --seed "$1" --out "$o/shards" --format gen9randombattle \
    --workers "$WORKERS" --v2-src "$T/src" --device cuda --progress 0 --overwrite > "$o/shard-$2.log" 2>&1 8>&-; }
for SEED in ${HR_SEEDS:-9150201 9150202}; do
  O=$D/eval/$SEED; mkdir -p "$O/shards"; [ ! -s "$O/VOID" ] || continue
  nets="halfrate $(sha256sum "$N1" | cut -c1-16) control $(sha256sum "$N2" | cut -c1-16) seed $SEED shards $NSH x $SP"
  [ -s "$O/NETS" ] || echo "$nets" > "$O/NETS"; [ "$(cat "$O/NETS")" = "$nets" ] || die "networks or numbers changed since the first shard"
  say "$nets: start"
  for try in 1 2 3; do
    for j in $(seq 0 $((NSH - 1))); do while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n || true; done; one "$SEED" "$j" & done; wait
    n=0; for j in $(seq 0 $((NSH - 1))); do ok "$SEED" "$j" && n=$((n + 1)); done; [ "$n" -lt "$NSH" ] || break; say "try $try: $n of $NSH shards are whole"
  done
  [ "$n" -eq "$NSH" ] || die "only $n of $NSH shards after three tries: $(cat "$O"/check-*.txt | tail -n 1)"
  "$PY" "$T/scripts/netv2_halfrate/score.py" score "$O/shards" "$N1" "$N2" "$SEED" "$SP" "$NSH" "$D/TIME" > "$O/score.txt" 2>&1 || die "scoring failed: $(tail -n 1 "$O/score.txt")"
  if grep -q '^VOID' "$O/score.txt"; then cp "$O/score.txt" "$O/VOID"; [ -s "$O/VOID" ] || die "VOID not written"; say "$(cat "$O/VOID")"; continue; fi
  grep -qE '^(ADVANCE|CLOSED|UNDECIDED|MATCHED DECISIONS ONLY)' "$O/score.txt" || die "no verdict: $(tail -n 1 "$O/score.txt")"
  final "$O/score.txt"
done
echo "NO VERDICT: the match was void twice" > "$D/eval/none.txt"; final "$D/eval/none.txt"
