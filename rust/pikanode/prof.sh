ulimit -Su hard; G=/vol/bitbucket/fr1226/gloria; REPO=$1; hostname
export PYTHONPATH=$REPO/src:$REPO PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="${3:-$G/.node/bin/node}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $REPO; rm -f /tmp/prof.jsonl; $G/.venv/bin/python rust/pikanode/prof.py --net $2 --seed 999302 --pairs 2 --worlds 64 --depth 4 --replace --fast --device cuda --out /tmp/prof.jsonl
