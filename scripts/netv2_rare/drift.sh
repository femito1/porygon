#!/usr/bin/env bash
# drift.sh [WORKERS] : the matches of DRIFT-PREREG.md with the code of eval.sh. A step of an allocation that trains nothing. Finished shards are kept; no score before all are there.
set -euo pipefail; ulimit -Su hard
B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; G=$B/gloria; PY=$G/.venv/bin/python; D=$R/council/rare-20261218; OUT=$D/eval/drift; W=${1:-12}; per=2000; n=10
mkdir -p "$OUT"; say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
sum() { sha256sum "$1" | cut -d' ' -f1; }
P4=$R/pkmnbot/P4.pt; [ "$(sum "$P4")" = 48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d ]
src=$R/council/resume-20261214/cd4955/source.tar.gz; [ "$(sum "$src")" = 123dd49dd8db6d202a37c079e563e427063541961b8dfab5a9c377fbe6a92c06 ]
S=$(mktemp -d /tmp/rare-drift.XXXXXX); trap 'rc=$?; rm -rf "${S:?}"; [ "$rc" = 0 ] || say "FAILED ($rc)"' EXIT
tar -xzf "$src" -C "$S"; cd "$S"; unset PORYGON_V22A
export PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$B/porygon-ws-fastenv/ps-2026-11" SPD_FASTENV_JS="$S/fastenv/js" PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -e "$OUT/NETS" ]; then
  { echo "S $D/S-ckpt.pt"
    for t in 5405 5420 5435 5450 5465; do
      f=$(for c in "$R"/runs/r1/20261217-091316-1584278/G9q/checkpoints/ckpt_*.pt; do s=${c##*_}; [ "$((10#${s%.pt}))" -lt "${t}000000" ] || { echo "$c"; break; }; done)
      [ -n "$f" ]; echo "g$t $f"
    done; } | while read -r name f; do echo "$name $f $(sum "$f")"; done > "$OUT/NETS.tmp"
  [ "$(wc -l < "$OUT/NETS.tmp")" = 6 ]; mv "$OUT/NETS.tmp" "$OUT/NETS"
fi
play() { # NAME NET OPPONENT SEED SHARD
  local to new; to=$OUT/$1/$(printf 'shard-%04d' "$5"); [ ! -d "$to" ] || return 0
  mkdir -p "$OUT/$1"; new=$(mktemp -d "$OUT/.new.XXXXXX")
  "$PY" scripts/wsp/spd_h2h.py run --a "v2:$2,temperature=0.5" --b "v2:$3,temperature=0.5" --pairs $per --shard "$5" --seed "$4" --format gen9randombattle \
    --workers "$W" --battles 48 --device cuda --v2-src "$S/src" --out "$new/play" --progress 300 2>&1 < /dev/null | sed 's/A win rate.*ties)/(win rate withheld)/' > "$new/log"
  mv "$new/play/$(printf 'shard-%04d' "$5").jsonl" "$new/games.jsonl"; rm -rf "${new:?}/play"; [ "$(wc -l < "$new/games.jsonl")" = $per ]; mv -T "$new" "$to"; say "$1 shard $5 done"
}
say "start on $(hostname), $W workers"
while read -r name f sha; do [ "$(sum "$f")" = "$sha" ]; done < "$OUT/NETS"
for ((k = 0; k < n; k++)); do
  while read -r name f sha; do play "$name" "$f" "$P4" 121820 "$k"; done < "$OUT/NETS"
  play direct "$D/arms/rare/final.pt" "$D/arms/control/final.pt" 121822 "$k"
done
"$PY" -I "$D/eval/drift_score.py" "$D/eval" > "$OUT/.result"; mv "$OUT/.result" "$OUT/RESULT.txt"; say COMPLETE
