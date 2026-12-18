#!/usr/bin/env bash
# eval.sh primary|p3|smoke [FROM TO] : the raw-network matches of PREREG.md, as a step of an allocation that trains nothing (1 GPU, all its CPUs).
#   primary  rare and control each against P4, pairs 0..19999, seed 121820 ; scored once, when every shard of both arms is there
#   p3       the same against P3, pairs 0..3999, seed 121821 (diagnostic, no rule)
#   smoke    S (the fork's start) and P3 against P4, pairs 0..199, seed 121899: the same path with nets that are not the arms; its score means nothing
# Shards of 2,000 pairs (smoke: 100), rare then control for each shard. FROM TO: only these shards, so that two allocations can share the work.
# A shard is played in a private folder and published whole, by one rename: of two jobs that play the same shard the first one counts. Win rates of single shards are cut out of
# logs and records; nothing is printed before score.py has checked every registered game.
set -euo pipefail; ulimit -Su hard
MODE=$1; B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; G=$B/gloria; PY=$G/.venv/bin/python; D=$R/council/rare-20261218; OUT=$D/eval/$MODE
P4=$R/pkmnbot/P4.pt; P3=$R/runs/pretrain/P3-g9-s2.pt; A=$D/arms/rare/final.pt; C=$D/arms/control/final.pt; per=2000
case $MODE in
  primary) opp=$P4 seed=121820 pairs=20000 ;;
  p3) opp=$P3 seed=121821 pairs=4000 ;;
  smoke) opp=$P4 seed=121899 pairs=200 per=100 A=$D/S-ckpt.pt C=$P3 ;;
  *) echo "usage: eval.sh primary|p3|smoke [FROM TO]" >&2; exit 2 ;;
esac
n=$((pairs / per)); from=${2:-0} to=${3:-$((n - 1))}; rule=; [ "$MODE" = primary ] || rule=--no-rule
[[ $from =~ ^[0-9]+$ && $to =~ ^[0-9]+$ ]] && [ "$from" -le "$to" ] && [ "$to" -lt "$n" ] || { echo "shards 0..$((n - 1))" >&2; exit 2; }
mkdir -p "$OUT"; say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
trap 'rc=$?; [ "$rc" = 0 ] || say "FAILED ($rc) at line $LINENO"' EXIT
sum() { sha256sum "$1" | cut -d' ' -f1; }
[ "$(sum "$P4")" = 48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d ]
[ "$(sum "$P3")" = 620146b08a5302ffd52e03463f42cb9455e549f4ed986b5bb1c660f7b355d622 ]
[ "$(sum "$D/eval/score.py")" = 5aaa821594b360d3b36e8a4c6655f5a7e43171c74c85ba47e3da8751d964ac21 ]
if [ "$MODE" != smoke ]; then  # both arms ended at N, and the finals are the ones named when they were published
  [ -e "$D/ARMS_DONE" ] && [ ! -e "$D/FAILED" ]
  done=$(grep 'ARMS_DONE: ' "$D/STATUS" | tail -1); sa=$(sum "$A") sc=$(sum "$C")
  [[ $done == *"rare ${sa:0:16} at "*"control ${sc:0:16} at "* ]]
fi
src=$R/council/resume-20261214/cd4955/source.tar.gz  # the code that played the transfer matches (P4, G9q's checkpoints) on 12-16
[ "$(sum "$src")" = 123dd49dd8db6d202a37c079e563e427063541961b8dfab5a9c377fbe6a92c06 ]
S=$(mktemp -d /tmp/rare-eval.XXXXXX); trap 'rc=$?; rm -rf "${S:?}"; [ "$rc" = 0 ] || say "FAILED ($rc)"' EXIT
tar -xzf "$src" -C "$S"; cd "$S"; unset PORYGON_V22A  # its own-Tera input is off: the arms train without it; nothing else differs in what a net sees
W=$(($(nproc) - 1))  # before the export: nproc obeys OMP_NUM_THREADS
export PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$B/porygon-ws-fastenv/ps-2026-11" SPD_FASTENV_JS="$S/fastenv/js" PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
say "$MODE, shards $from..$to of $n, $W workers, $(hostname), A $(sum "$A" | cut -c1-12), control $(sum "$C" | cut -c1-12), opponent $(sum "$opp" | cut -c1-12), seed $seed"
for ((k = from; k <= to; k++)); do
  for arm in rare control; do
    net=$A; [ $arm = rare ] || net=$C
    name=$(printf 'shard-%04d' "$k"); to_dir=$OUT/$arm/$name; [ ! -d "$to_dir" ] || continue
    mkdir -p "$OUT/$arm"; new=$(mktemp -d "$OUT/.new-$arm-$k.XXXXXX"); play=$S/play-$arm-$k
    { sum "$net"; sum "$opp"; } > "$new/nets.sha256"
    "$PY" scripts/wsp/spd_h2h.py run --a "v2:$net,temperature=0.5" --b "v2:$opp,temperature=0.5" --pairs $per --shard "$k" --seed $seed --format gen9randombattle \
      --workers "$W" --battles 48 --device cuda --v2-src "$S/src" --out "$play" --progress 300 2>&1 < /dev/null | sed 's/A win rate.*ties)/(win rate withheld)/' > "$new/log"
    { sum "$net"; sum "$opp"; } >> "$new/nets.sha256"
    "$PY" -I -c 'import json, sys; m = json.load(open(sys.argv[1])); m.pop("summary"); assert m["versions"]["pokemon_showdown_commit"]; json.dump(m, open(sys.argv[2], "w"), indent=1)' "$play/$name.meta.json" "$new/meta.json"
    cp "$play/$name.jsonl" "$new/games.jsonl"; [ "$(wc -l < "$new/games.jsonl")" = $per ]
    if mv -T "$new" "$to_dir" 2>/dev/null; then say "$arm shard $k done"; else rm -rf "${new:?}"; [ -d "$to_dir" ]; say "$arm shard $k: another job was first"; fi
  done
done
for arm in rare control; do
  have=$(find "$OUT/$arm" -mindepth 1 -maxdepth 1 -name 'shard-????' | wc -l); [ "$have" = "$n" ] || { say "$arm: $have of $n shards so far, not scored"; exit 0; }
done
if [ -e "$OUT/RESULT.txt" ]; then say "already scored"; exit 0; fi
res=$(mktemp "$OUT/.result.XXXXXX")
"$PY" "$D/eval/score.py" "$OUT" $pairs $per $seed "$A" "$C" "$opp" $rule > "$res"
ln "$res" "$OUT/RESULT.txt" 2>/dev/null || [ -s "$OUT/RESULT.txt" ]; rm -f "$res"; say "COMPLETE"
