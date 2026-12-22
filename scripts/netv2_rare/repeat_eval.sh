#!/usr/bin/env bash
# repeat_eval.sh [WORKERS] : the matches of REPEAT-PREREG.md with the code of eval.sh / drift.sh. A step of an allocation that trains nothing.
#   repeat  council/rare-20261218/repeat/final.pt against P4, pairs 0..19999, seed 121820 (the primary test's teams): the rule
#   direct  repeat against the first rare network, pairs 0..19999, seed 121823: reported, no rule
# Shards of 2,000 pairs, published whole by one rename; finished shards are kept. No win rate is printed before repeat_score.py has checked every game.
set -euo pipefail; ulimit -Su hard
B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; G=$B/gloria; PY=$G/.venv/bin/python; D=$R/council/rare-20261218; OUT=$D/eval/repeat; W=${1:-7}; per=2000; n=10
mkdir -p "$OUT"; say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
sum() { sha256sum "$1" | cut -d' ' -f1; }
P4=$R/pkmnbot/P4.pt; [ "$(sum "$P4")" = 48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d ]
NET=$D/repeat/final.pt; [ -e "$D/repeat/DONE" ] && [ ! -e "$D/repeat/FAILED" ]
grep -q "DONE $(sum "$NET" | cut -c1-16) at " "$D/repeat/STATUS"
A=$D/arms/rare/final.pt; [ "$(sum "$A" | cut -c1-16)" = 00adba5e66902003 ]
src=$R/council/resume-20261214/cd4955/source.tar.gz; [ "$(sum "$src")" = 123dd49dd8db6d202a37c079e563e427063541961b8dfab5a9c377fbe6a92c06 ]
S=$(mktemp -d /tmp/rare-repeat.XXXXXX); trap 'rc=$?; rm -rf "${S:?}"; [ "$rc" = 0 ] || say "FAILED ($rc)"' EXIT
tar -xzf "$src" -C "$S"; cd "$S"; unset PORYGON_V22A
export PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$B/porygon-ws-fastenv/ps-2026-11" SPD_FASTENV_JS="$S/fastenv/js" PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
play() { # NAME NET OPPONENT SEED SHARD
  local to new; to=$OUT/$1/$(printf 'shard-%04d' "$5"); [ ! -d "$to" ] || return 0
  mkdir -p "$OUT/$1"; new=$(mktemp -d "$OUT/.new.XXXXXX")
  "$PY" scripts/wsp/spd_h2h.py run --a "v2:$2,temperature=0.5" --b "v2:$3,temperature=0.5" --pairs $per --shard "$5" --seed "$4" --format gen9randombattle \
    --workers "$W" --battles 48 --device cuda --v2-src "$S/src" --out "$new/play" --progress 300 2>&1 < /dev/null | sed 's/A win rate.*ties)/(win rate withheld)/' > "$new/log"
  mv "$new/play/$(printf 'shard-%04d' "$5").jsonl" "$new/games.jsonl"; rm -rf "${new:?}/play"; [ "$(wc -l < "$new/games.jsonl")" = $per ]; mv -T "$new" "$to"; say "$1 shard $5 done"
}
say "start on $(hostname), $W workers, net $(sum "$NET" | cut -c1-16)"
for ((k = 0; k < n; k++)); do play repeat "$NET" "$P4" 121820 "$k"; done
for ((k = 0; k < n; k++)); do play direct "$NET" "$A" 121823 "$k"; done
"$PY" -I "$D/eval/repeat_score.py" "$D/eval" > "$OUT/.result"; mv "$OUT/.result" "$OUT/RESULT.txt"; say COMPLETE
