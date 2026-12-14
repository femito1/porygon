#!/usr/bin/env bash
set -euo pipefail
# Use the pinned upstream opponent and helper supplied by the benchmark setup.
app=$(realpath "$1")
psbot=$(realpath "$2")
focal=$(realpath "$3")
out=$(realpath -m "$4")
pairs=$5
seed=$6
iterations=$7
label=$8
root=$(cd "$(dirname "$0")/.." && pwd)
py=${PORYGON_PYTHON:-$root/.venv/bin/python}
ps=${PORYGON_PS:-$root/.showdown-eval}
if ((iterations > 0)); then
    : "${FOULPLAY_DIR:?pinned Foul Play checkout}"
    : "${FOULPLAY_PYTHON:?Python with the Gen 9 Tera-enabled engine}"
    search=(--search-iters "$iterations" --search-trace "$out/search.jsonl")
else
    search=(--app-net)
fi
cd "$root"
mkdir "$out"
port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
serverpid=
peer=
finish() {
    if [[ -n "$peer" ]]; then kill "$peer" 2>/dev/null || true; fi
    if [[ -n "$serverpid" ]]; then kill -- "-$serverpid" 2>/dev/null || true; fi
}
trap finish EXIT
trap 'exit 124' TERM
cat > "$out/loopback.cjs" <<'JS'
const config = require(require("node:path").resolve("config/config.js"));
config.bindaddress = "127.0.0.1";
config.repl = false;
JS
(
    cd "$ps"
    export PORYGON_DUPLICATE="$label" PORYGON_DUPLICATE_GROUP='^porygonraw'
    export PORYGON_DUPLICATE_LOG="$out/battles.jsonl"
    exec setsid node --require "$out/loopback.cjs" pokemon-showdown start --skip-build --no-security "$port"
) > "$out/server.log" 2>&1 &
serverpid=$!
for ((i=0;i<80;i++)); do
    if (</dev/tcp/127.0.0.1/"$port") 2>/dev/null; then break; fi
    kill -0 "$serverpid"
    sleep .25
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONPATH="${PSBOT_DEPS:-}" "$py" -u scripts/bench_psbot_match.py "$psbot" \
    --psbot-training "$app" "${search[@]}" \
    --port "$port" --games "$((2*pairs))" --ready "$out/ready" > "$out/psbot.log" 2>&1 &
peer=$!
"$py" -u scripts/bench_psbot_match.py "$focal" --port "$port" --games "$((2*pairs))" \
    --seed "$seed" --ready "$out/ready" > "$out/porygon.log" 2>&1
wait "$peer"
peer=
"$py" scripts/bench_psbot_score.py "$out" "$pairs" > "$out/VERDICT.json"
cat "$out/VERDICT.json"
