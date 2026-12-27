#!/bin/bash
#SBATCH --job-name=ws-sizefinal
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/size-20261224/%j.out
# final.sbatch small|big|help WORKERS_SMALL WORKERS_BIG : the final matches (final.sh). If the training's own job ended too early, its arm is trained to the end here first.
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/size-20261224; ulimit -Su hard
if [ "$1" != help ] && [ ! -e "$D/$1/DONE" ] && [ ! -e "$D/STOP" ]; then bash "$D/code/scripts/netv2_size/train4.sh" "$1" || exit 1; fi
exec bash "$D/final-new/final.sh" "$@"
