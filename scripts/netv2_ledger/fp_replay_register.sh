#!/usr/bin/env bash
# fp_replay_register.sh DIR > REGISTRATION.sha256 : hashes of everything the replay runs (fp_replay_run.sh checks them before and after the games). The code and networks in DIR, and the
# programs outside it: shared shell code, both Showdown builds, Foul Play with its wrapper and engine, node, poke-env, torch's version. Not covered: the operating system and the rest of the Python packages.
set -euo pipefail
B=/vol/bitbucket/fr1226/porygon-ws-netv2 G=/vol/bitbucket/fr1226/gloria FP=/vol/bitbucket/fr1226/foul-play S=/vol/bitbucket/fr1226/gloria/.venv/lib/python3.12/site-packages
cd "$1"
{
  find code net.pt P4.pt -type f -not -path '*/__pycache__/*' -print0
  for ps in "$B/.showdown-eval" /vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11; do
    find "$ps/dist" -type f -name '*.js*' -print0
    printf '%s\0' "$ps/pokemon-showdown" "$ps/package-lock.json" "$ps/config/config.js"
  done
  find "$FP" \( -name '.venv*' -o -name .git -o -name __pycache__ \) -prune -o -type f -print0
  find "$FP/.venv-gen9/lib" "$G/.engine-gen9" "$S/poke_env" "$S/websockets" \( -name __pycache__ \) -prune -o -type f \( -name '*.py' -o -name '*.so' \) -print0
  printf '%s\0' "$B/scripts/netv2_common.sh" "$B/scripts/netv2_pool_ci.py" /vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/code/fp_fixed_iters.py "$G/.node/bin/node" "$S/torch/version.py"
} | sort -zu | xargs -0 -r sha256sum
