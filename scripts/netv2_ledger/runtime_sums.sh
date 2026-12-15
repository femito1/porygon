#!/usr/bin/env bash
# bash runtime_sums.sh {vf2|fp} : sha256 of everything a lane runs on that is not in its own directory (shared server, engine, Foul Play)
set -euo pipefail
V=/vol/bitbucket/fr1226; N=$V/porygon-ws-netv2
src() { find -L "$@" -type f \( -name '*.js' -o -name '*.json' -o -name '*.py' -o -name '*.so' -o -name '*.node' -o -name '*.sh' \) -not -path '*/logs/*' -not -path '*/__pycache__/*' -print0; }
case $1 in
  vf2) { src $V/porygon-ws-fastenv/ps-2026-11/dist; printf '%s\0' "$(realpath $V/gloria/.node/bin/node)"; } ;;
  fp) { src $V/porygon-ws-fastenv/ps-2026-11/dist $N/.showdown-eval/dist $V/gloria/.engine-gen9 $V/foul-play/fp
        printf '%s\0' "$(realpath $V/gloria/.node/bin/node)" $V/foul-play/*.py $N/.showdown-eval/config/config.js $N/scripts/netv2_common.sh $N/scripts/netv2_pool_ci.py; } ;;
esac | sort -zu | xargs -0 sha256sum
