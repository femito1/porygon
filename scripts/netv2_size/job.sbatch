#!/bin/bash
#SBATCH --job-name=ws-size
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/size-20261224/%j.out
# job.sbatch small | big : one arm of PREREG.md. The big one's job first makes the common start (base.pt, wide.pt, pool); nothing trains before the file GO.
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/size-20261224; F=$B/council/sight-20261220; ulimit -Su hard
if [ "$1" = big ] && [ ! -e "$D/READY" ]; then
  export PYTHONPATH=$B/tree-2e03cc6/src:$D/code PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
  cp "$F/sight-300.pt" "$D/base.pt" && [ "$(sha256sum "$D/base.pt" | cut -c1-16)" = a99f350ed3659e31 ] && echo a99f350ed3659e31 > "$D/BASE_SHA" || { echo "base"; exit 1; }
  (cd "$D/code" && "$PY" -m scripts.netv2_size.widen "$D/base.pt" "$D/wide.pt" && "$PY" -m scripts.netv2_size.same "$D/base.pt" "$D/wide.pt") || { echo "wide"; exit 1; }
  rm -rf "$D/pool.tmp"; cp -al "$F/sight/pool" "$D/pool.tmp" && mv "$D/pool.tmp" "$D/pool" && touch "$D/READY" || { echo "pool"; exit 1; }
fi
exec bash "$D/code/scripts/netv2_size/train.sh" "$1"
