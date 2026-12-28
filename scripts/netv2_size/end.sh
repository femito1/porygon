#!/usr/bin/env bash
# end.sh : a step in each of the two training jobs of SIZE (their old runners, held on purpose, would keep the jobs alive until 2027-01-01). Once both arms are trained to the end, it gives the card back, and the final starts there.
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/size-20261224; ulimit -Su hard
until [ -e $D/small/DONE ] && [ -e $D/big/DONE ]; do sleep 120; done
until ! pgrep -u "$USER" -f 'porygon.v2.train |netv2_size/train4.sh' > /dev/null; do sleep 30; done; sleep 60
echo "$(date -u +%FT%TZ) $SLURM_JOB_ID on $(hostname -s): both arms done, the job ends"; scancel "$SLURM_JOB_ID"
