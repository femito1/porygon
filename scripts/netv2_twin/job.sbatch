#!/bin/bash
#SBATCH --job-name=ws-twin
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/twin-20261224/%j.out
# job.sbatch WORKERS : prepares and checks once, then waits for the file GO (SIGHT's score says that this test is wanted, PREREG.md) and plays until all shards are there
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/twin-20261224; ulimit -Su hard
[ -e "$D/run/REGISTRATION.sha256" ] || bash "$D/new/run.sh" prepare || exit 1
[ -e "$D/CHECKED" ] || { bash "$D/new/run.sh" checks && bash "$D/new/run.sh" smoke && touch "$D/CHECKED"; } || exit 1
until [ -e "$D/GO" ]; do [ ! -e "$D/STOP" ] || exit 0; sleep 60; done
while [ "$(ls "$D/run/done" | grep -c '^twin\(new\)\?-')" -lt 2250 ]; do bash "$D/new/run.sh" run "$1"; sleep 600; done
