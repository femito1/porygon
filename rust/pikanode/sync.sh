#!/usr/bin/env bash
# sync.sh [ARGS of validate.js]: copy to the cluster, build there and run the exactness check (on the data host, job $JOB)
set -e; cd "$(dirname "$0")/../.."; export SSH_AUTH_SOCK=$(gpgconf --list-dirs agent-ssh-socket); R=/vol/bitbucket/fr1226/pikapro
tar cf - -C rust pikanode | ssh -o BatchMode=yes gpucluster3 "tar xf - -C $R"
tar cf - scripts/netv2_ledger scripts/netv2_early_turn/*.js fastenv | ssh -o BatchMode=yes gpucluster3 "tar xf - -C $R/repo"
ssh -o BatchMode=yes gpucluster3 "srun --jobid=${JOB:-1581184} --overlap --ntasks=1 --gres=none --mem=6G bash -c 'ulimit -Su hard; bash $R/build.sh 60; cd $R/pikanode; SHOW=${SHOW:-1} ${TRUE:+TRUE=1} PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 /vol/bitbucket/fr1226/gloria/.node/bin/node validate.js $R/repo ${1:-25} ${2:-1}'" </dev/null
