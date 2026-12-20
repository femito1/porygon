#!/bin/bash
#SBATCH --job-name=ws-diversity
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --exclude=dove04
#SBATCH --time=6-00:00:00
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/diversity-20261220/%j.out
# job 1 runs the speed test; both wait at most 3 h for the file GO (the rules checked and pushed), whose content is the number of blocks
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/diversity-20261220
[ "${1:-}" != smoke ] || bash $D/train.sh smoke
for _ in $(seq 180); do [ -s $D/GO ] && break; sleep 60; done
[ -s $D/GO ] || { echo "no GO"; exit 0; }
exec bash $D/train.sh "$(cat $D/GO)"
