# run.sh OUT WORKERS GAMES PER_GAME : BLIND (PREREG.md), all workers on one card
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/blind-20261217; . $B/pkmnbot/common.sh; cd $D/code; mkdir -p $D/$1
export PYTHONPATH=$D/code:$D/code/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for ((i = 0; i < $2; i++)); do $PORYGON_PYTHON -m scripts.netv2_blind.measure $B/pkmnbot/net.pt $B/pkmnbot/P4.pt $D/streams $D/$1/$i.jsonl $i $2 $3 $4 > $D/$1/$i.log 2>&1 & done
wait; echo "exit" >> $D/$1/DONE
