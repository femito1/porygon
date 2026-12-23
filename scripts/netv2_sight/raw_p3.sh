#!/usr/bin/env bash
# raw_p3.sh : the diagnostic of SEARCH-PREREG.md (no rule): sight and blind raw (temperature 0.5) against P3, 20,000 pairs each, seed 8291000. Match code of eval.sh. A step of an allocation
# that trains nothing; it first waits for RARE's raw diagnostic on the same card. Finished shards of 400 pairs are kept.
set -uo pipefail; ulimit -Su hard
W=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$W/council/sightsearch-20261223; H=$W/council/p1-tera/h2h; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python; O=$D/raw; R=$W/council/raresearch-20261221/raw
mkdir -p "$O"; exec 9> "$O/lock"; flock -n 9 || { echo "already running"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$O/STATUS"; }
[ "$(md5sum < "$H/spd_h2h_tera.py" | cut -c1-8)" = 669386f3 ] && [ "$(md5sum < "$H/spd_host.js" | cut -c1-8)" = d1b10ac2 ] || { say "STOPPED: not the pinned match code"; exit 1; }
say "armed on $(hostname)"; until [ -e "$R/RESULT.txt" ]; do sleep 60; done
export H2H_DIR=$H SPD_FASTENV_JS=$W/tree-2e03cc6/fastenv/js PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1
one() { [ -f "$O/$1/shard-$(printf %04d "$2").jsonl" ] || "$PY" "$H/spd_h2h_tera.py" run --a "v2:$D/$1/net.pt,temperature=0.5" --b "v2:$D/P3.pt,temperature=0.5" --pairs 400 --shard "$2" --seed 8291000 --out "$O/$1" \
  --format gen9randombattle --workers 4 --v2-src "$W/tree-2e03cc6/src" --device cuda --progress 0 --overwrite > "$O/$1-$2.log" 2>&1 9>&-; }
count() { ls "$O"/{sight,blind}/ 2>/dev/null | grep -c '^shard-[0-9]*\.jsonl$'; }
mkdir -p "$O/sight" "$O/blind"; say "start"
for try in 1 2 3; do
  for k in $(seq 0 49); do for a in sight blind; do while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n || true; done; one $a "$k" & done; done; wait
  [ "$(count)" -lt 100 ] || break; say "try $try: $(count) of 100 shards"
done
[ "$(count)" = 100 ] || { say "STOPPED: shards missing"; exit 1; }
"$PY" -I - "$O" > "$O/.result" <<'P'
import glob, json, math, sys
s, void = {}, 0
for a in ("sight", "blind"):
    r = [json.loads(l) for f in sorted(glob.glob(f"{sys.argv[1]}/{a}/shard-*.jsonl")) if not f.endswith(".part.jsonl") for l in open(f)]
    s[a] = {x["pair"]: x["score"] for x in r}; void += sum(g["void"] for x in r for g in x["games"]); assert len(r) == 20000 and set(s[a]) == set(range(20000))
def ci(x):
    m = sum(x) / len(x); return f"{100 * m:+.2f} +-{196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)):.2f}"
print("raw against P3: sight", ci(list(s["sight"].values())), " blind", ci(list(s["blind"].values())), " sight minus blind, paired", ci([s["sight"][i] - s["blind"][i] for i in range(20000)]), " void games", void)
P
mv "$O/.result" "$O/RESULT.txt"; say COMPLETE
