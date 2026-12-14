#!/usr/bin/env bash
# The deployed network against PSBot's app with search, three matches side by side (PREREG.md).
source "$(dirname "$1")/common.sh"
root=$(dirname "$D"); A=$S/assets; F=$B/foul-play; mkdir "$A" "$S/code" "$S/upstream" "$S/foul-play"
tar -xzf "$D/psbot-assets.tar.gz" -C "$A"
printf '%s  %s\n' \
 eb2e5f9002a590d2f486623f7112d62d13d0d47dcc7a60fda1d8b3b2875ff9ea "$A/learner_update_024381.pt" \
 1461d2c4acd145a617b96e0a026ee45d9eb9ca9e1d72eefa1f27f4a78444142f "$A/showdown.tar.gz" \
 7965d8b335b716f7d7e146fa93ad787160b65bd07a208ecd4bfaabc8d40e50d2 "$G/.engine-gen9/poke_engine/poke_engine.cpython-312-x86_64-linux-gnu.so" \
 6a4b6fc8391d334e252001d8a48ec383159a7ccfdcab23830ab6def00aab793c "$D/gen9randombattle.json" | sha256sum -c -
for item in porygon:code psbot-app:upstream foul-play:foul-play; do tar -xzf "$D/${item%%:*}-source.tar.gz" -C "$S/${item#*:}"; done
mkdir -p "$S/foul-play/fp/data/pkmn_sets_cache"; cp "$D/gen9randombattle.json" "$S/foul-play/fp/data/pkmn_sets_cache/"
for k in 0 1 2; do
  mkdir "$S/server-$k"; tar -xzf "$A/showdown.tar.gz" -C "$S/server-$k"; ln -s "$G/.showdown-eval/node_modules" "$S/server-$k/node_modules"
  mkdir -p "$S/server-$k/logs/"{repl,chat,modlog} "$S/server-$k/databases"
done
cat > "$S/fp-python" <<W
#!/usr/bin/env bash
export PYTHONPATH="$G/.engine-gen9:$G/src"
exec "$F/.venv-gen9/bin/python" "\$@"
W
chmod u+x "$S/fp-python"
export PYTHONPATH="$S/code/src" PORYGON_PYTHON="$PY" FOULPLAY_DIR="$S/foul-play" FOULPLAY_PYTHON="$S/fp-python" PSBOT_DEPS="$A/deps"
cp "$S/focal.pt" "$S/net.pt"
cd "$S/code"
run() {  # SHARD PAIRS SEED ITERATIONS LABEL
  PORYGON_PS="$S/server-$1" bash scripts/bench_psbot_search.sh "$S/upstream/app" "$A/learner_update_024381.pt" "$S/net.pt" \
    "$S/$5" "$2" "$3" "$4" "porygon-psbot-$5" > "$S/$5-run.log" 2>&1 < /dev/null
}
echo SMOKE > "$D/STATUS"; run 0 2 8264939 10000 smoke-8264939  # excluded; the reference network
cp "$S/smoke-8264939/VERDICT.json" "$D/SMOKE.json"
echo WAITING > "$D/STATUS"
until grep -qE '^(COMPLETE|FAILED)' "$root/fpext/STATUS"; do sleep 60; done
"$PY" - "$root" "$S/focal.pt" > "$D/NETWORK.json" <<'PY'
import json, re, sys
from pathlib import Path
root, reference = Path(sys.argv[1]), sys.argv[2]
lower = {}
for name in ("g9q", "p4"):
    file = root / "fpext" / f"{name}.txt"
    if file.exists():
        point, half = map(float, re.search(r": ([0-9.]+)% ± ([0-9.]+)%", file.read_text()).groups())
        lower[name] = point - half
passed = [name for name, value in lower.items() if value > 55.8]
pick = passed[0] if passed else "reference"
if len(passed) == 2:
    pick = "p4" if json.loads((root / "cdp4/lines.json").read_text())["candidate_score_95"]["interval"][0] > 0.5 else "g9q"
path = {"g9q": root / "cd4955/cooled.pt", "p4": root / "cdp4/cooled.pt", "reference": reference}[pick]
print(json.dumps({"foul_play_lower_bounds": lower, "passed": passed, "network": pick, "path": str(path)}, indent=1))
PY
net=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["path"])' "$D/NETWORK.json"); cp "$net" "$S/net.pt"; (cd "$S" && sha256sum net.pt) > "$D/NETWORK.sha256"
echo PLAYING > "$D/STATUS"; pids=()
for k in 0 1 2; do run $k 128 $((8264940 + k)) 88000 deploy-$((8264940 + k)) & pids+=($!); sleep 20; done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
tar -czf "$D/matches.tar.gz" -C "$S" $(cd "$S" && ls -d smoke-* deploy-*)
"$PY" - "$S" > "$D/VERDICT.json.tmp" <<'PY'
import json, statistics, sys
from pathlib import Path
root, points, shards = Path(sys.argv[1]), [], []
for seed in (8264940, 8264941, 8264942):
    d = root / f"deploy-{seed}"
    verdict = json.loads((d / "VERDICT.json").read_text())
    search = verdict["clients"][1]["search"]
    ok = verdict["pairs"] == 128 and search["wrong_budget"] == 0 and search["completed"] >= 0.95 * search["asked"]
    shards.append({"seed": seed, "valid": ok, **verdict})
    pairs = {}
    for row in map(json.loads, (d / "battles.jsonl").read_text().splitlines()):
        pairs.setdefault(row["pair"], []).append({"porygonraw": 1, "psbotraw": 0, "": 0.5}[row["winner"]])
    points += [sum(v) / 2 for v in pairs.values()]
mean = statistics.mean(points); half = 1.96 * statistics.stdev(points) / len(points) ** 0.5
valid = all(s["valid"] for s in shards) and len(points) == 384
reading = "VOID" if not valid else "PORYGON STRONGER" if mean - half > 0.5 else "PSBOT STRONGER" if mean + half < 0.5 else "LEVEL WITHIN THE INTERVAL"
print(json.dumps({"pairs": len(points), "score": mean, "interval_95": [mean - half, mean + half], "valid": valid, "reading": reading, "shards": shards}, indent=1))
PY
mv "$D/VERDICT.json.tmp" "$D/VERDICT.json"; ((bad == 0)); fin
