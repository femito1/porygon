#!/usr/bin/env bash
# trend.sh : PREREG.md on a card that trains nothing. 16 saved networks of the main line against SIGHT and P3, raw; scored once. Finished shards are kept, so it can be started again. Made from netv2_noaux/eval.sh.
set -uo pipefail; ulimit -Su hard 2>/dev/null; unset PYTHONOPTIMIZE
S=/homes/fr1226/porygon-runs D=$S/trend T=$S/trend/tree POOL=$S/sighted/pool; G=/vol/bitbucket/fr1226/gloria H=/vol/bitbucket/fr1226/porygon-ws-netv2/council/p1-tera/h2h PY=$G/.venv/bin/python PAR=${1:-3}
cd "$D" || exit 1; exec 8> "$D/lock"; flock -n 8 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) trend: $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
[ ! -s "$D/RESULT.txt" ] || exit 0
[ "$(md5sum < "$H/spd_h2h_tera.py" | cut -c1-8)" = 669386f3 ] && [ "$(md5sum < "$H/spd_host.js" | cut -c1-8)" = d1b10ac2 ] || die "the match code is not the pinned one"
if [ ! -s "$D/PICKED" ]; then "$PY" - "$POOL" > "$D/PICKED.tmp" <<'P' || die "the networks"
import sys
from pathlib import Path
n = {int(p.stem): p for p in Path(sys.argv[1]).glob("*.pt") if p.exists() and p.stem.isdigit() and int(p.stem) > 6785600000}
a, b = min(n), max(n)
c = [min(n, key=lambda t: abs(t - (a + (b - a) * i / 15))) for i in range(16)]
assert len(set(c)) == 16
print("\n".join(f"{t} {n[t].name}" for t in c))
P
  mv "$D/PICKED.tmp" "$D/PICKED"; fi
N=/tmp/trend-nets; mkdir -p "$N" "$D/nets-sha" "$D/shards"; trap 'rm -rf /tmp/trend-nets' EXIT  # copies on this machine: the line's keeper may thin the folder meanwhile
while read -r t f; do cp -L "$POOL/$f" "$N/$t.pt" || die "$f"; x=$(sha256sum < "$N/$t.pt" | cut -c1-16); [ -s "$D/nets-sha/$t" ] || echo "$x" > "$D/nets-sha/$t"; [ "$(cat "$D/nets-sha/$t")" = "$x" ] || die "$f has changed"; done < "$D/PICKED"
cp "$S/deduce/net.pt" "$N/SIGHT.pt" && cp "$S/deduce/P3.pt" "$N/P3.pt" || die "opponents"
[ "$(sha256sum < "$N/SIGHT.pt" | cut -c1-16)" = 7969697382c42b9d ] && [ "$(sha256sum < "$N/P3.pt" | cut -c1-16)" = 620146b08a5302ff ] || die "not the registered opponents"
awk -v n="$N" '{print $1, n "/" $1 ".pt"}' "$D/PICKED" > "$D/NETS"
export H2H_DIR=$H SPD_FASTENV_JS=$T/fastenv/js PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ok() { local f; f=$D/shards/$1-$2/shard-$(printf %04d "$3").jsonl; [ -f "$f" ] && "$PY" "$T/scripts/netv2_trend/score.py" shard "$f" "$N/$1.pt" "$N/$2.pt" "$2" 2> "$D/shards/$1-$2/check-$3.txt"; }
one() {  # NETWORK OPPONENT SHARD
  local o=$D/shards/$1-$2 a=$N/$1.pt b=$N/$2.pt seed=9140301; ! ok "$1" "$2" "$3" || return 0; [ "$2" = SIGHT ] || seed=9140302
  [ $(($3 % 2)) = 0 ] || { a=$N/$2.pt; b=$N/$1.pt; }
  mkdir -p "$o"; "$PY" "$H/spd_h2h_tera.py" run --a "v2:$a,temperature=0.5" --b "v2:$b,temperature=0.5" --pairs 400 --shard "$3" --seed $seed --out "$o" --format gen9randombattle --workers 3 --v2-src "$T/src" --device cuda --progress 0 --overwrite > "$o/shard-$3.log" 2>&1 8>&-; }
say "$(wc -l < "$D/PICKED") networks, $(head -n 1 "$D/PICKED" | cut -d' ' -f1) to $(tail -n 1 "$D/PICKED" | cut -d' ' -f1): start on $(hostname -s)"
for try in 1 2 3; do
  for k in $(seq 0 7); do while read -r t _; do for o in SIGHT P3; do while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n || true; done; one "$t" "$o" "$k" < /dev/null & done; done < "$D/PICKED"; done; wait
  n=0; for k in $(seq 0 7); do while read -r t _; do for o in SIGHT P3; do ok "$t" "$o" "$k" && n=$((n + 1)); done; done < "$D/PICKED"; done; say "try $try: $n of 256 shards are whole"; [ $n -lt 256 ] || break
done
[ "$n" = 256 ] || die "shards are missing: $(cat "$D"/shards/*/check-*.txt | tail -n 1 | cut -c1-300)"
"$PY" "$T/scripts/netv2_trend/score.py" "$D/shards" "$D/NETS" "$N/SIGHT.pt" "$N/P3.pt" > "$D/RESULT.tmp" 2> "$D/score.err" || die "scoring: $(cat "$D/RESULT.tmp" "$D/score.err" | tail -n 1)"
mv "$D/RESULT.tmp" "$D/RESULT.txt"; say "$(head -n 2 "$D/RESULT.txt" | tr '\n' ' ')"
