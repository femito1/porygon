# runs/g9/INLINE_CMD: the DEPTH probe on the A40 while G9P4 is paused (it resumes by itself afterwards)
D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/depth-20261217
date -u; timeout 25200 bash "$D/run.sh" main --positions 20480000 --test-games 20000 --workers 8; echo "probe ended with $?"; date -u
