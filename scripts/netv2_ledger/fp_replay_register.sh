#!/usr/bin/env bash
# fp_replay_register.sh DIR > REGISTRATION.sha256 : hashes of everything the replay runs (fp_replay_run.sh checks them before and after the games). The code and networks in DIR, and the
# programs outside it: shared shell code, both Showdown builds with the packages they load, Foul Play with its wrapper and engine, node, Python,
# poke-env, torch's version. fp_replay_run.sh makes the list again and compares, so an added file shows as well. Not covered: the operating system, the driver, and the rest of the Python packages (torch's libraries: 5 GB on a slow disk).
set -euo pipefail
export LC_ALL=C
B=/vol/bitbucket/fr1226/porygon-ws-netv2 G=/vol/bitbucket/fr1226/gloria FP=/vol/bitbucket/fr1226/foul-play S=/vol/bitbucket/fr1226/gloria/.venv/lib/python3.12/site-packages
cd "$1"
{
  find code net.pt P4.pt -type f -not -path '*/__pycache__/*' -print0
  for ps in "$B/.showdown-eval" /vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11; do
    find -L "$ps/dist" "$ps/node_modules" -type f \( -name '*.js' -o -name '*.json' -o -name '*.node' \) -print0
    printf '%s\0' "$ps/pokemon-showdown" "$ps/package-lock.json" "$ps/config/config.js"
  done
  find "$FP" \( -name '.venv*' -o -name .git -o -name __pycache__ \) -prune -o -type f -print0
  find "$FP/.venv-gen9/lib" "$G/.engine-gen9" "$G/src" "$S/poke_env" "$S/websockets" \( -name __pycache__ \) -prune -o -type f \( -name '*.py' -o -name '*.so' \) -print0
  printf '%s\0' "$B/scripts/netv2_common.sh" "$B/scripts/netv2_pool_ci.py" /vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/code/fp_fixed_iters.py "$G/.node/bin/node" "$(readlink -f "$G/.venv/bin/python")" "$(readlink -f "$FP/.venv-gen9/bin/python")" "$S/torch/version.py"
} | sort -zu | xargs -0 -r sha256sum
