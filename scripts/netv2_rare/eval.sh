#!/usr/bin/env bash
# eval.sh primary|p3|smoke [FROM TO] : the raw-network matches of PREREG.md, as a step of an allocation that trains nothing (1 GPU, all its CPUs).
#   primary  rare and control each against P4, pairs 0..19999, seed 121820 ; scored once, when every shard of both arms is there
#   p3       the same against P3, pairs 0..3999, seed 121821 (diagnostic, no rule)
#   smoke    S (the fork's start) and P3 against P4, pairs 0..199, seed 121899: the same path with nets that are not the arms; its score means nothing
# Shards of 2,000 pairs (smoke: 100), rare then control for each shard. FROM TO: only these shards, so that two allocations can share the work.
# A finished shard is kept, an unfinished one is played again from its start. Win rates of single shards stay in the logs; only score.py's line is the result.
set -euo pipefail; ulimit -Su hard
MODE=$1; B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; G=$B/gloria; PY=$G/.venv/bin/python; D=$R/council/rare-20261218; OUT=$D/eval/$MODE
P4=$R/pkmnbot/P4.pt; P3=$R/runs/pretrain/P3-g9-s2.pt; A=$D/arms/rare/final.pt; C=$D/arms/control/final.pt; per=2000
case $MODE in
  primary) opp=$P4 seed=121820 pairs=20000 ;;
  p3) opp=$P3 seed=121821 pairs=4000 ;;
  smoke) opp=$P4 seed=121899 pairs=200 per=100 A=$D/S-ckpt.pt C=$P3 ;;
  *) echo "usage: eval.sh primary|p3|smoke [FROM TO]" >&2; exit 2 ;;
esac
n=$((pairs / per)); from=${2:-0} to=${3:-$((n - 1))}
mkdir -p "$OUT"; say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
trap 'rc=$?; [ "$rc" = 0 ] || say "FAILED ($rc) at line $LINENO"' EXIT
sum() { sha256sum "$1" | cut -d' ' -f1; }
[ "$(sum "$P4")" = 48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d ]
[ "$(sum "$P3")" = 620146b08a5302ffd52e03463f42cb9455e549f4ed986b5bb1c660f7b355d622 ]
[ "$(sum "$D/eval/score.py")" = bbb3b8990c346522dc3905bc53fe77d6f0a8b29460df15f6e40d94ac41bc3977 ]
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
    f=$OUT/$arm/$(printf 'shard-%04d' "$k"); [ -s "$f.jsonl" ] && continue
    "$PY" scripts/wsp/spd_h2h.py run --a "v2:$net,temperature=0.5" --b "v2:$opp,temperature=0.5" --pairs $per --shard "$k" --seed $seed --format gen9randombattle \
      --workers "$W" --battles 48 --device cuda --v2-src "$S/src" --out "$OUT/$arm" --progress 300 > "$OUT/$arm-$k.log" 2>&1 < /dev/null
    [ "$(wc -l < "$f.jsonl")" = $per ]; say "$arm shard $k done"
  done
done
for arm in rare control; do
  have=$(find "$OUT/$arm" -name 'shard-????.jsonl' | wc -l); [ "$have" = "$n" ] || { say "$arm: $have of $n shards so far, not scored"; exit 0; }
done
if [ -e "$OUT/RESULT.txt" ]; then say "already scored"; exit 0; fi
"$PY" "$D/eval/score.py" "$OUT/rare" "$OUT/control" $pairs > "$OUT/RESULT.tmp"; mv "$OUT/RESULT.tmp" "$OUT/RESULT.txt"; say "COMPLETE"
