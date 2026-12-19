# 8 more pairs for the stored TRAINING positions (KTUNE step 3); files one after another, ten at a time, until the deadline of the step
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2; K=$B/council/ktune-20261219; D=$B/council/rare-20261218; . $B/pkmnbot/common.sh; cd $K/code-more; mkdir -p $K/more-in $K/more
export PYTHONPATH=$K/code-more:$K/code-more/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 K D PORYGON_PYTHON
ls $D/labels-frozen/*.jsonl | xargs -P 10 -I{} $PORYGON_PYTHON -c '
import sys, json, re, hashlib, os
f = sys.argv[1]; out = os.environ["K"] + "/more-in/" + re.search(r"(\d+)\.jsonl", f)[1] + ".jsonl"
with open(f) as i, open(out, "w") as o:
    c = i.readline(); o.write(c); seed = json.loads(c)["seed"]
    for l in i:
        if l.startswith("{\"kind\": \"root\""):
            g = seed + ":" + json.loads(re.match(r"\{\"kind\": \"root\", \"id\": (\"\d+\")", l)[1])
            if int(hashlib.sha256(("learn" + g).encode()).hexdigest()[:8], 16) / 2**32 >= .25: o.write(l)
' {}
wc -l $K/more-in/*.jsonl | tail -1; echo "$(date -u +%T) playing"
ls $K/more-in | sed 's/.jsonl//' | xargs -P 10 -I{} bash -c '$PORYGON_PYTHON -m scripts.netv2_rare.roots --net $D/S-ckpt.pt --seed {} --games 20000 --pairs 8 --batch 32 --park 32 --more $K/more-in/{}.jsonl --device cuda --out $K/more/{}.jsonl > $K/more/{}.log 2>&1 || echo "{} failed"'
echo "$(date -u +%T) ALL FILES"
