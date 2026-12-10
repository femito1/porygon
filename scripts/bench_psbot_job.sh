#!/usr/bin/env bash
set -euo pipefail

D=$(cd "$1" && pwd)
port=$2
build=$3
W=/vol/bitbucket/fr1226
G=$W/gloria
P=$W/porygon-ws-fastenv
PY=$G/.venv/bin/python
focal=${4:-$P/nets/g9q-cd-2035.04M.pt}
focal_sha=${5:-de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6}
reference=${6:-}
opponent=$D/learner_update_024381.pt
serverpid=
peerpid=

finish() {
    rc=$?
    if [[ -n "$peerpid" ]]; then kill "$peerpid" 2>/dev/null || true; fi
    if [[ -n "$serverpid" ]]; then kill -- "-$serverpid" 2>/dev/null || true; fi
    if ((rc)); then printf 'FAILED exit %s\n' "$rc" > "$D/STATUS"; fi
}
trap finish EXIT
trap 'exit 124' TERM
cd "$D"
date -u +%FT%TZ > STARTED
printf 'PREFLIGHT\n' > STATUS
sha256sum --check --strict REGISTRATION.sha256 > preflight.log
printf '%s  %s\n' \
    "$focal_sha" "$focal" \
    eb2e5f9002a590d2f486623f7112d62d13d0d47dcc7a60fda1d8b3b2875ff9ea "$opponent" \
    1461d2c4acd145a617b96e0a026ee45d9eb9ca9e1d72eefa1f27f4a78444142f "$build" \
    | sha256sum --check --strict >> preflight.log
if [[ -n "$reference" ]]; then
    printf '%s  %s\n' a9b1603148814f949be71bff13b6e9ac4ac89f06a374d455f373b4695d5d426f "$reference" \
        | sha256sum --check --strict >> preflight.log
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
server=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/porygon-psbot-server.XXXXXX")
tar -xzf "$build" -C "$server"
ln -s "$G/.showdown-eval/node_modules" "$server/node_modules"
mkdir -p "$server/logs/"{repl,chat,modlog} "$server/databases"
cat > loopback.cjs <<'JS'
const config = require(require("node:path").resolve("config/config.js"));
config.bindaddress = "127.0.0.1";
config.repl = false;
JS

match() {
    local label=$1 pairs=$2 seed=$3
    local out=$D/$label
    mkdir "$out"
    printf '%s\n' "$label" > "$D/STATUS"
    if (</dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
        printf 'port in use: %s\n' "$port" >&2
        return 1
    fi
    (
        cd "$server"
        export PORYGON_DUPLICATE="porygon-psbot-$label-$seed" PORYGON_DUPLICATE_GROUP='^porygonraw'
        export PORYGON_DUPLICATE_LOG="$out/battles.jsonl"
        exec setsid "$G/.node/bin/node" --require "$D/loopback.cjs" pokemon-showdown start --skip-build --no-security "$port"
    ) > "$out/server.log" 2>&1 &
    serverpid=$!
    for ((i=0;i<600;i++)); do
        if (</dev/tcp/127.0.0.1/"$port") 2>/dev/null; then break; fi
        kill -0 "$serverpid"
        sleep .3
    done
    (</dev/tcp/127.0.0.1/"$port") 2>/dev/null
    env PYTHONPATH="$D/deps" TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 "$PY" "$D/code/scripts/bench_psbot_match.py" \
        "$opponent" --psbot-training "$D/upstream/training" --port "$port" --games "$((2*pairs))" \
        --ready "$out/ready" > "$out/psbot.log" 2>&1 &
    peerpid=$!
    env PYTHONPATH="$D/code/src" "$PY" "$D/code/scripts/bench_psbot_match.py" \
        "$focal" --port "$port" --games "$((2*pairs))" --seed "$seed" --ready "$out/ready" > "$out/porygon.log" 2>&1
    wait "$peerpid"
    peerpid=
    kill -- "-$serverpid"
    wait "$serverpid" 2>/dev/null || true
    serverpid=
    local -a comparison=()
    if [[ "$label" == primary && -n "$reference" ]]; then
        comparison=(--reference "$reference")
    fi
    "$PY" "$D/code/scripts/bench_psbot_score.py" "$out" "$pairs" "${comparison[@]}" > "$out/VERDICT.json.incoming"
    mv "$out/VERDICT.json.incoming" "$out/VERDICT.json"
}

smoke_seed=8264861
if [[ -n "$reference" ]]; then smoke_seed=8264863; fi
match smoke 2 "$smoke_seed"
port=$((port + 1))
match primary 128 8264862
date -u +%FT%TZ > FINISHED
printf 'COMPLETE\n' > STATUS
