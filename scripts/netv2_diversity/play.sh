#!/usr/bin/env bash
# play.sh FIRST LAST [WORKERS] : PREREG.md, all cells of blocks FIRST..LAST with the match code of netv2_rare/drift.sh. A step of an allocation that trains nothing.
# play.sh replay BLOCK CELL [WORKERS] : one cell again on team seed + 500, as CELL.replay, for a cell that score.py found to hold more than 1% void games.
# Needs every run of those blocks DONE. Finished shards are kept; win rates are withheld from the logs; score.py is run by hand, once.
set -euo pipefail; ulimit -Su hard
RE=; if [ "$1" = replay ]; then RE=$3; set -- "$2" "$2" "${4:-12}"; fi
B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; G=$B/gloria; PY=$G/.venv/bin/python; D=$R/council/diversity-20261220; OUT=$D/eval; W=${3:-12}; per=2000; n=10
mkdir -p "$OUT"; say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
sum() { sha256sum "$1" | cut -d' ' -f1; }
declare -A NET=([P4]=$R/pkmnbot/P4.pt [G9s]=$R/runs/g9s-parked/final_model.pt [G9P4]=$R/council/transfer-20261216/g9p4-3085.pt)
[ "$(sum "${NET[P4]}")" = 48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d ]
[ "$(sum "${NET[G9s]}")" = f0cacfd680b28b0a151f2d4860d4f91e6a175825aff28574d30e4f25fe376e1d ]
[ "$(sum "${NET[G9P4]}")" = d4cab2e4988a70aeb09ee170860a1c2fc41eb521139aa37723c7be72cc78d1b5 ]
src=$R/council/resume-20261214/cd4955/source.tar.gz; [ "$(sum "$src")" = 123dd49dd8db6d202a37c079e563e427063541961b8dfab5a9c377fbe6a92c06 ]
T=$(mktemp -d /tmp/diversity.XXXXXX); trap 'rc=$?; rm -rf "${T:?}"; [ "$rc" = 0 ] || say "FAILED ($rc)"' EXIT
tar -xzf "$src" -C "$T"; cd "$T"; unset PORYGON_V22A
fix=$D/spd_h2h.fixed.py; [ "$(sum "$fix")" = e0fcc4933926979e08f4f69037bacd464f4dba6a67324aee6b91e1ef70ed3003 ]; cp "$fix" scripts/wsp/spd_h2h.py # PREREG.md, "Change of 2026-12-24": a position without a legal move no longer ends the match
export PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$B/porygon-ws-fastenv/ps-2026-11" SPD_FASTENV_JS="$T/fastenv/js" PYTHONPATH="$T/src:$T" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
play() { # BLOCK CELL SEED SHARD [.replay] : CELL = A-B, A one of O H S, B one of O P4 G9s G9P4
  local b=$1 cell=$2 dir=$2${5:-} to new a o; to=$OUT/$b/$dir/$(printf 'shard-%04d' "$4"); [ ! -d "$to" ] || return 0
  a=$D/runs/$b-${cell%%-*}/final.pt; o=${cell#*-}; if [ "$o" = O ]; then o=$D/runs/$b-O/final.pt; else o=${NET[$o]}; fi
  mkdir -p "$OUT/$b/$dir"; new=$(mktemp -d "$OUT/.new.XXXXXX"); { sum "$a"; sum "$o"; } > "$new/nets.sha256"
  "$PY" scripts/wsp/spd_h2h.py run --a "v2:$a,temperature=0.5" --b "v2:$o,temperature=0.5" --pairs $per --shard "$4" --seed "$3" --format gen9randombattle \
    --workers "$W" --battles 48 --device cuda --v2-src "$T/src" --out "$new/play" --progress 300 2>&1 < /dev/null | sed 's/A win rate.*ties)/(win rate withheld)/' > "$new/log"
  { sum "$a"; sum "$o"; } >> "$new/nets.sha256"
  "$PY" -I -c 'import json, sys; m = json.load(open(sys.argv[1])); m.pop("summary"); assert m["versions"]["pokemon_showdown_commit"]; json.dump(m, open(sys.argv[2], "w"), indent=1)' "$new/play/$(printf 'shard-%04d' "$4").meta.json" "$new/meta.json"
  mv "$new/play/$(printf 'shard-%04d' "$4").jsonl" "$new/games.jsonl"; rm -rf "${new:?}/play"; [ "$(wc -l < "$new/games.jsonl")" = $per ]; mv -T "$new" "$to"
}
say "start on $(hostname -s), blocks $1 to $2, $W workers"
for ((i = $1; i <= $2; i++)); do
  b=$(printf 'b%02d' "$i"); for a in O H S; do [ -e "$D/runs/$b-$a/DONE" ] || { say "$b-$a is not trained"; exit 1; }; done
  if [ -n "$RE" ]; then for ((k = 0; k < n; k++)); do play "$b" "$RE" $((8300500 + 1000 * i)) "$k" .replay; done; say "$b $RE replayed"; continue; fi
  for c in O-P4 O-G9s H-G9s S-P4 H-P4 S-G9s H-O S-O O-G9P4 H-G9P4 S-G9P4; do
    for ((k = 0; k < n; k++)); do play "$b" "$c" $((8300000 + 1000 * i)) "$k"; done; say "$b $c played"
  done
done
say "COMPLETE $1 to $2"
