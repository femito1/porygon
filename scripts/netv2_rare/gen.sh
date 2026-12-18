# gen.sh OUT FIRST_SEED PROCS GAMES [PICK] : RARE labels (roots.py), PROCS processes on one card, seeds FIRST_SEED..FIRST_SEED+PROCS-1, net = the start net S
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218; . $B/pkmnbot/common.sh; cd $D/code; mkdir -p "$D/$1"
export PYTHONPATH=$D/code:$D/code/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
S=${RARE_NET:-$D/S.pt}
for ((i = 0; i < $3; i++)); do
  seed=$(( $2 + i ))
  $PORYGON_PYTHON -m scripts.netv2_rare.roots --net "$S" --seed $seed --games $4 --batch 16 --pick "${5:-critic}" --device cuda --out "$D/$1/roots-$seed.jsonl" > "$D/$1/roots-$seed.log" 2>&1 &
  pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
echo "exit $bad failed" >> "$D/$1/DONE"
