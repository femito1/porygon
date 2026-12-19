# CAUSE-PREREG.md on one card: what = lessons (test A) | judge (test B, SHARDS files, PROCS at a time)
set -u; ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218; R=$B/council/cause-20261219; . $B/pkmnbot/common.sh; cd $R/code || exit 1
export PYTHONPATH=$R/code:$R/code/src OPENBLAS_NUM_THREADS=1 PORYGON_GEN=9 PYTHONDONTWRITEBYTECODE=1 R D PORYGON_PYTHON
case $1 in
lessons) OMP_NUM_THREADS=4 $PORYGON_PYTHON scripts/netv2_rare/lessons.py "$D/labels-frozen/*.jsonl" "$D/uniform/*.jsonl" $D/S-ckpt.pt $R/lessons.json > $R/lessons.log 2>&1; echo "lessons ended with $?" >> $R/STATUS;;
judge) export OMP_NUM_THREADS=1; mkdir -p $R/judged
  one() { f=$1; $PORYGON_PYTHON -m scripts.netv2_rare.roots --net $D/S-ckpt.pt --foes $R/nets/P4.pt $R/nets/G9s.pt --seed ${f%%-*} --games 20000 --pairs 8 --batch 32 --park 16 --more $R/in/$f.jsonl --device cuda --out $R/judged/$f.jsonl > $R/judged/$f.log 2>&1 || echo "$f failed" >> $R/STATUS; }
  export -f one; ls $R/in/*.jsonl | xargs -n1 basename -s .jsonl | shuf --random-source=<(yes) | xargs -P ${PROCS:-6} -I{} bash -c 'one {}'
  echo "$(date -u +%FT%TZ) judge COMPLETE" >> $R/STATUS;;
esac
