#!/usr/bin/env bash
# run.sh DIR WORKERS PAIRS : every cell of PREREG.md -> DIR/cells/NAME.jsonl ; finished cells are kept
set -euo pipefail; ulimit -Su hard
D=$1 W=$2 N=$3; B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; F=$B/porygon-ws-fastenv; G=$B/gloria; PY=$G/.venv/bin/python
S=$(mktemp -d /tmp/transfer.XXXXXX); trap 'rm -rf "${S:?}"' EXIT
tar -xzf "$R/council/resume-20261214/cd4955/source.tar.gz" -C "$S"; mkdir -p "$D/cells" "$S/n"
cp "$F/nets/g9q-cd-605.04M.pt" "$S/n/a605.pt"; cp "$F/nets/g9q-cd-2035.04M.pt" "$S/n/a2035.pt"; cp "$R/pkmnbot/net.pt" "$S/n/a4960.pt"
cp "$R/pkmnbot/P4.pt" "$S/n/P4.pt"; cp "$R/runs/g9s-parked/final_model.pt" "$S/n/G9s.pt"; cp "$D/g9p4-3085.pt" "$S/n/G9P4.pt"
(cd "$S/n" && sha256sum ./*.pt) > "$D/NETS.sha256.tmp"; if [ -f "$D/NETS.sha256" ]; then cmp "$D/NETS.sha256.tmp" "$D/NETS.sha256"; else mv "$D/NETS.sha256.tmp" "$D/NETS.sha256"; fi
export PATH="$G/.node/bin:$PATH" PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$F/ps-2026-11" SPD_FASTENV_JS="$S/fastenv/js" PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
want='de82e0dd75b0 b7957be4c74d 363404a17d7a 48926a2c88fe'; for h in $want; do grep -q "^$h" "$D/NETS.sha256"; done
for c in a4960:a2035:0:H a2035:a4960:H:H a4960:P4:0:N a2035:P4:0:N a605:P4:0:N a4960:G9s:0:N a2035:G9s:0:N a605:G9s:0:N a2035:a605:0:H a605:a2035:H:H a4960:G9P4:0:N a2035:G9P4:0:N a605:G9P4:0:N; do
  IFS=: read -r a b first n <<< "$c"; n=${n/H/$((N / 2))} n=${n/N/$N} first=${first/H/$((N / 2))}
  [ -f "$D/cells/$a-$b.jsonl" ] && continue
  "$PY" scripts/wsp/spd_h2h.py run --a "v2:$S/n/$a.pt,t=0.5" --b "v2:$S/n/$b.pt,t=0.5" --pairs "$n" --first "$first" --seed 8270217 --format gen9randombattle --out "$S/$a-$b" --workers "$W" --battles 128 --device cuda --progress 300 > "$D/$a-$b.log" 2>&1 < /dev/null
  f=("$S/$a-$b"/shard-*[0-9].jsonl); [ "${#f[@]}" = 1 ]
  cp "$S/$a-$b"/shard-*.meta.json "$D/cells/$a-$b.meta.json"; cp "${f[0]}" "$D/cells/$a-$b.tmp"; mv "$D/cells/$a-$b.tmp" "$D/cells/$a-$b.jsonl"
done
touch "$D/finished"
