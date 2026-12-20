# run.sh FIRST_SEED LAST_SEED GAMES PROCS OUTDIR : one card; a finished seed is never played again, an unfinished one starts anew
set -u; ulimit -Su hard; T=/vol/bitbucket/fr1226/porygon-ws-netv2/council/third-20261220; . $T/../../pkmnbot/common.sh; cd $T/code || exit 1
export PYTHONPATH=$T/code:$T/code/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PORYGON_GEN=9 PYTHONDONTWRITEBYTECODE=1 T PORYGON_PYTHON GAMES=$3 OUT=$T/$5; mkdir -p $OUT
one() { [ -e $OUT/$1.jsonl ] || $PORYGON_PYTHON -m scripts.netv2_third.measure --net $T/nets/S.pt --others $T/nets/P4.pt $T/nets/G9s.pt --judge $T/nets/J.pt --seed $1 --games $GAMES --device cuda --out $OUT/$1.jsonl > $OUT/$1.log 2>&1 || echo "$(date -u +%FT%TZ) seed $1 failed" >> $OUT/STATUS; }
export -f one; seq $1 $2 | xargs -P $4 -I{} bash -c 'one {}'; echo "$(date -u +%FT%TZ) seeds $1-$2 ended" >> $OUT/STATUS
