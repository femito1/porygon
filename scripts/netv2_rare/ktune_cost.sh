# ktune_cost.sh OUT GAMES : what a RARE position and a playout pair cost (KTUNE-PREREG.md, step 1). Run alone on the card: six generators at once, as in production.
# One line per process in OUT/cost.tsv: K, first seed, seed, seconds from the first row to the end of the process, kept positions, games, start and end (unix time).
# CODE = folder of the generator (default: the one that made the RARE labels).
set -u; ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218; . $B/pkmnbot/common.sh; C=${CODE:-$D/code}; cd "$C" || exit 1
export PYTHONPATH=$C:$C/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OUT=$1; GAMES=$2; mkdir -p "$OUT" || exit 1
one() {  # one K FIRST_SEED SEED
  local f=$OUT/k$1-$3.jsonl pid t0 t1
  $PORYGON_PYTHON -m scripts.netv2_rare.roots --net "$D/S-ckpt.pt" --seed "$3" --games "$GAMES" --batch 16 --pairs "$1" --device cuda --out "$f" > "$OUT/k$1-$3.log" 2>&1 & pid=$!
  until [ -s "$f" ] || ! kill -0 $pid 2>/dev/null; do sleep 0.1; done; t0=$(date +%s.%N)  # loading the net is no cost of a position
  wait $pid || { echo "k$1 seed $3 failed" >> "$OUT/FAILED"; return 1; }; t1=$(date +%s.%N)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(awk "BEGIN {print $t1 - $t0}")" "$(grep -c '^{"kind": "root"' "$f")" "$GAMES" "$t0" "$t1" >> "$OUT/cost.tsv"
}
run() { for i in 0 1 2 3 4 5; do one "$1" "$2" $(($2 + i)) & done; wait; echo "$(date -u +%FT%TZ) K $1 seeds $2+ done" >> "$OUT/STATUS"; }
for k in 2 8 32; do run $k 9001; done
for k in 32 8 2; do run $k 9011; done
[ ! -e "$OUT/FAILED" ] && [ "$(wc -l < "$OUT/cost.tsv")" = 36 ] && echo "$(date -u +%FT%TZ) COMPLETE" >> "$OUT/STATUS" || { echo "$(date -u +%FT%TZ) FAILED" >> "$OUT/STATUS"; exit 1; }
