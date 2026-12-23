#!/usr/bin/env bash
# search_raw.sh [WORKERS] : the raw diagnostic of SEARCH-PREREG.md (no rule): rare, blind and live, temperature 0.5, no search, against P3 (seed 8291000) and J (8291500), pairs 0..19999.
# Same code as eval.sh / repeat_eval.sh. A step of an allocation that trains nothing. Finished shards of 2,000 pairs are kept; no win rate is printed before all are there.
set -euo pipefail; ulimit -Su hard
B=/vol/bitbucket/fr1226; R=$B/porygon-ws-netv2; G=$B/gloria; PY=$G/.venv/bin/python; D=$R/council/raresearch-20261221; OUT=$D/raw; W=${1:-7}; per=2000; n=10
mkdir -p "$OUT"; exec 9> "$OUT/lock"; flock -n 9 || { echo "already running"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || { say "$1: not the registered file"; exit 1; }; }
need "$D/rare/net.pt" 00adba5e66902003; need "$D/blind/net.pt" c77985ba1078bfd6; need "$D/live/net.pt" 363404a17d7a2527; need "$D/P3.pt" 620146b08a5302ff; need "$D/J.pt" d4cab2e4988a70ae
src=$R/council/resume-20261214/cd4955/source.tar.gz; need "$src" 123dd49dd8db6d20
S=$(mktemp -d /tmp/rare-raw.XXXXXX); trap 'rc=$?; rm -rf "${S:?}"; [ "$rc" = 0 ] || say "FAILED ($rc)"' EXIT
tar -xzf "$src" -C "$S"; cd "$S"; unset PORYGON_V22A
export PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$B/porygon-ws-fastenv/ps-2026-11" SPD_FASTENV_JS="$S/fastenv/js" PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
play() { # ARM FOE SEED SHARD
  local to new; to=$OUT/$1-$2/$(printf 'shard-%04d' "$4"); [ ! -d "$to" ] || return 0
  mkdir -p "$OUT/$1-$2"; new=$(mktemp -d "$OUT/.new.XXXXXX")
  "$PY" scripts/wsp/spd_h2h.py run --a "v2:$D/$1/net.pt,temperature=0.5" --b "v2:$D/$2.pt,temperature=0.5" --pairs $per --shard "$4" --seed "$3" --format gen9randombattle \
    --workers "$W" --battles 48 --device cuda --v2-src "$S/src" --out "$new/play" --progress 300 2>&1 < /dev/null | sed 's/A win rate.*ties)/(win rate withheld)/' > "$new/log"
  mv "$new/play/$(printf 'shard-%04d' "$4").jsonl" "$new/games.jsonl"; rm -rf "${new:?}/play"; [ "$(wc -l < "$new/games.jsonl")" = $per ]; mv -T "$new" "$to"; say "$1-$2 shard $4 done"
}
say "start on $(hostname), $W workers"
for ((k = 0; k < n; k++)); do for a in rare blind live; do play $a P3 8291000 "$k"; play $a J 8291500 "$k"; done; done
"$PY" -I - "$OUT" > "$OUT/.result" <<'P'
import json, math, sys
from pathlib import Path
O, A, F, N = Path(sys.argv[1]), ("rare", "blind", "live"), ("P3", "J"), 20000
s, void = {}, 0
for a in A:
    for f in F:
        r = [json.loads(l) for k in range(10) for l in open(O / f"{a}-{f}" / f"shard-{k:04d}" / "games.jsonl")]
        s[a, f] = {x["pair"]: x["score"] for x in r}; void += sum(g["void"] for x in r for g in x["games"])
        assert len(r) == N and set(s[a, f]) == set(range(N)), (a, f, "pairs missing or double")
def ci(x):
    m = sum(x) / len(x); return 100 * m, 196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))
print("void games", void, "of", 2 * N * 6)
for a in A: print(a, "  ".join("%s %.2f +-%.2f" % (f, *ci(list(s[a, f].values()))) for f in F))
for b in ("blind", "live"):
    d = {f: ci([s["rare", f][i] - s[b, f][i] for i in range(N)]) for f in F}
    print(f"rare minus {b}: {sum(d[f][0] for f in F) / 2:+.2f} +-{math.hypot(*(d[f][1] for f in F)) / 2:.2f} (95%)  ", "  ".join("%s %+.2f +-%.2f" % (f, *d[f]) for f in F))
P
mv "$OUT/.result" "$OUT/RESULT.txt"; say COMPLETE
