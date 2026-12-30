#!/usr/bin/env bash
# prepare.sh : on a T4: MAIN7085's program with the changed files of new/ over it, the checks of PREREG.md, the folder with its two lists. Finished steps stay. The state is on the home disk.
set -uo pipefail; ulimit -Su hard; S=/homes/fr1226/porygon-runs M=/homes/fr1226/porygon-runs/main7085 D=/homes/fr1226/porygon-runs/moves PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
say() { echo "$(date -u +%FT%TZ) prepare ($(hostname -s)): $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
cd "$D" || exit 1; exec 9> lock; flock -n 9 || exit 1; mkdir -p claims parts done checks
if [ ! -d code ]; then rm -rf code.tmp; cp -r "$M/code" code.tmp && cp new/{deep.py,host.js,worlds.js,deep_tasks.py,deep_score.py} code.tmp/scripts/netv2_ledger/ && mkdir -p code.tmp/scripts/netv2_moves code.tmp/scripts/netv2_main7085 && cp new/{check.js,moves_score.py} code.tmp/scripts/netv2_moves/ &&
  cp new/score.py code.tmp/scripts/netv2_main7085/ && find code.tmp -name __pycache__ -prune -exec rm -r {} + && mv code.tmp code || die "code"; fi
for f in P3 P4 G; do [ -e $f.pt ] || ln "$M/$f.pt" $f.pt || die $f; done; [ -e net.pt ] || ln "$M/sight/net.pt" net.pt || die net
for x in P3.pt:620146b08a5302ff P4.pt:48926a2c88fe211a G.pt:b585f6a0914aa997 net.pt:7969697382c42b9d; do [ "$(sha256sum "${x%:*}" | cut -c1-16)" = "${x#*:}" ] || die "$x: not the registered file"; done
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$D/code/src:$D/code"
if [ ! -e CHECKED ]; then cd code || die code; say "checks start"; pids=(); rm -f "$D"/checks/*
  timeout 1500 "$PORYGON_NODE" scripts/netv2_moves/check.js 60 11 > "$D/checks/random.txt" 2>&1 & pids+=($!)
  ONLY=Zoroark,Ditto,Mew timeout 1500 "$PORYGON_NODE" scripts/netv2_moves/check.js 60 12 > "$D/checks/disguise.txt" 2>&1 & pids+=($!)
  play() { local out=$1 net2=$2 seed=$3 n=$4; shift 4; nice -n 19 "$PY" -m scripts.netv2_ledger.deep --net "$D/net.pt" --seed "$seed" --pairs "$n" --worlds 64 --depth 8 --mean --fast --foe-depth 4 --foe-net "../$net2.pt" --first 1.0 --later 1.0 --other ../P4.pt "$@" --device cuda --out "$D/checks/$out" 2> "$D/checks/$out.err" < /dev/null; }
  { play usual.jsonl P3 8292000 8 && play movessmoke-MP3-0.jsonl P3 8298000 2 --know moves && play movessmoke-MG-0.jsonl G 8298500 2 --know moves; } & pids+=($!)  # one after the other: the card is shared with matches
  for p in "${pids[@]}"; do wait "$p" || die "a check failed: $(grep -h WRONG "$D"/checks/*.txt | head -n 3 | tr '\n' ' ') $(tail -qn 1 "$D"/checks/*.err | tr '\n' ' ' | cut -c1-300)"; done
  for a in MP3 MG; do "$PY" scripts/netv2_ledger/deep_score.py check "$D/checks/movessmoke-$a-0.jsonl" "movessmoke-$a-0" "$D/net.pt" || die "the small shard of $a"; done
  "$PY" - "$M/checks/new-P3.jsonl" "$D/checks" <<'P' > "$D/checks/result.txt" 2>&1 || die "checks: $(tail -n 1 "$D/checks/result.txt")"
import json, sys
def read(p):
    r = [x for x in map(json.loads, open(p)) if x['kind'] != 'config']
    for x in r: x.pop('seconds', None)
    return r
a, b = read(sys.argv[1]), read(f'{sys.argv[2]}/usual.jsonl')
assert len(a) > 100 and a == b, 'the usual search does not play the games of MAIN7085\'s program'
print(len(a), 'records the same as with the program of MAIN7085')
for t in ('MP3', 'MG'):
    w = read(f'{sys.argv[2]}/movessmoke-{t}-0.jsonl')[-1]
    assert w['errors'] == 0 and w['why'].get('told: Pokemon', 0) > 100, w
    print(t, {k: v for k, v in w['why'].items() if 'told' in k})
P
  cd "$D"; touch CHECKED; say "checks passed: $(tr '\n' ';' < checks/result.txt)"
fi
cd "$D"; if [ ! -e REGISTRATION.sha256 ]; then
  "$PY" code/scripts/netv2_ledger/deep_tasks.py moves > tasks-front.txt && tac tasks-front.txt > tasks-back.txt && [ "$(wc -l < tasks-front.txt)" = 600 ] || die "lists"
  ({ find code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ./*.pt tasks-*.txt | grep -v net.pt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "registration"; say "registered: 600 shards, to be played after MAIN7085 and TERASEARCH or SIXTURNS"
fi
