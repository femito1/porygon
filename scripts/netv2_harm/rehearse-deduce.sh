#!/usr/bin/env bash
# rehearse-deduce.sh : DEDUCE's way from "ADVANCE" to "READY" with the real programs, before the match has a verdict: a made-up verdict in a folder of its own, other seeds (8310000), only the 24 pilot games an arm against Foul Play, no result read.
# Before that: (1) the repaired evidence.js plays two of the match's smoke shards as the match's program does, (2) after it, the live player searches the same in the trial's program as in the live bot's. Everything in promote/reh-deduce.
set -uo pipefail; ulimit -Su hard; S=/homes/fr1226/porygon-runs R=$S/promote/reh-deduce X=$S/deduce-match PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
mkdir -p "$R"/{deduce-match,main7085,promote/DEDUCE} && cd "$R" || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }
for _ in $(seq 240); do [ -s "$X/code/scripts/netv2_ledger/DEDUCE_WORLDS" ] && break; sleep 60; done; [ -s "$X/code/scripts/netv2_ledger/DEDUCE_WORLDS" ] || { say "no number of worlds after four hours"; exit 1; }
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -e fixed-same ]; then  # (1)
  rm -rf fixed; cp -al "$X/code" fixed && rm fixed/scripts/netv2_deduce/evidence.js && cp "$S/promote/deduce-new/evidence.js" fixed/scripts/netv2_deduce/ || exit 1; ln -sf "$X"/{P3,P4,G}.pt .; pids=()
  for c in match fixed; do code=$X/code; [ $c = match ] || code=$R/fixed; for a in EP3 EG; do ( cd "$code"; export PYTHONPATH="$code/src:$code"
      read -r module seed pairs rest < <("$PY" -c "import sys; sys.path.insert(0, 'scripts/netv2_ledger'); from deep_tasks import task; m, s, p, a = task('deducesmoke-$a-0'); print(m, s, p, *a)")
      rm -f "$R/$c-$a.jsonl"; "$PY" -m scripts.netv2_ledger.$module --net "$X/run/net.pt" --seed "$seed" --pairs "$pairs" ${rest//..\//$R/} --device cuda --out "$R/$c-$a.jsonl" 2> "$R/$c-$a.err" < /dev/null ) & pids+=($!); done; done
  for p in "${pids[@]}"; do wait "$p" || { say "FAILED: a smoke shard"; tail -n 2 ./*.err; exit 1; }; done
  for a in EP3 EG; do "$PY" -c "
import json, sys
a, b = ([x for x in map(json.loads, open(p)) if x['kind'] != 'config'] for p in sys.argv[1:])
for x in a + b: x.pop('seconds', None)
print('SAME' if a == b and len(a) > 20 else 'DIFFERENT', len(a), len(b)); sys.exit(a != b or len(a) <= 20)" match-$a.jsonl fixed-$a.jsonl || { say "FAILED: the repaired cache plays another game against $a"; exit 1; }; done; touch fixed-same; say "the repaired file plays both smoke shards as the match's program does"
fi
echo ADVANCE > deduce-match/RESULT.txt; ln -sfn "$X/code" deduce-match/code; ln -sfn "$S/bot" bot; ln -sfn "$S/promote/new" promote/new; ln -sfn "$S/promote/deduce-new" promote/deduce-new
sed 's/seed=8309000/seed=8310000/; s/ \$seed play > / $seed rehearse > /; s#once "$H/HARM.txt" "$PY" "$H/new/score.py" "$H"#once "$H/HARM.txt" echo "REHEARSAL -> ON TO THE ARENA TRIAL"#' "$S/promote/promote.sh" > promote.sh
[ "$(diff "$S/promote/promote.sh" promote.sh | grep -c '^>')" = 3 ] || { say "the rehearsal's changes do not fit"; exit 1; }
F_HOME=$R bash promote.sh DEDUCE; T=$R/promote/DEDUCE/trial; [ -s "$T/READY" ] || { say "FAILED: not ready"; tail -n 3 promote/DEDUCE/harm/STATUS promote/DEDUCE/trial/test.txt 2>/dev/null; exit 1; }
for c in live trial; do code=$S/bot/code-best; [ $c = live ] || code=$T/code  # (2)
  (cd "$code" && PYTHONPATH="$code/src:$code" "$PY" "$S/promote/new/same_live.py" "$S/bot/sight.pt" "$T/arms.json" live "$S/deduce-match-new/requests.json.gz" "$R/search-$c.json") || { say "FAILED: the recorded requests in $c"; exit 1; }; done
"$PY" "$S/promote/new/same_live.py" same search-live.json search-trial.json || { say "FAILED: the live player searches otherwise in the trial's program"; exit 1; }
rm -rf fixed promote/DEDUCE/harm/code "$T/code"; say "REHEARSED: $(cat "$T/READY")"  # the copies of the program that this rehearsal made go; the home folder may only hold so many files
