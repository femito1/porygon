#!/usr/bin/env bash
# prepare.sh : on a machine with an idle card: the program (COUNTER's tree with the live source of today over it), the checks of PREREG.md that must pass before the first game, then the incumbent's folder with its two lists. Finished steps stay.
set -uo pipefail; ulimit -Su hard; S=/homes/fr1226/porygon-runs D=/homes/fr1226/porygon-runs/main7085 PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; O=/vol/bitbucket/fr1226/porygon-ws-netv2/council/sightsearch-20261223
say() { echo "$(date -u +%FT%TZ) prepare ($(hostname -s)): $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
need() { [ "$(sha256sum "$1" | cut -c1-16)" = "$2" ] || die "$1: not the registered file"; }
cd "$D" || exit 1; exec 9> lock; flock -n 9 || exit 1
if [ ! -d code ]; then rm -rf code.tmp; cp -r "$S/counter/code" code.tmp && rm -f code.tmp/scripts/netv2_ledger/COUNTER_WORLDS && cp -r new/src/. code.tmp/src/ && cp -r new/scripts/. code.tmp/scripts/ && find code.tmp -name __pycache__ -prune -exec rm -r {} + && mv code.tmp code || die "code"; fi
for f in P3 P4 G; do [ -e $f.pt ] || ln "$S/counter/$f.pt" $f.pt || die $f; done; need P3.pt 620146b08a5302ff; need P4.pt 48926a2c88fe211a; need G.pt b585f6a0914aa997
mkdir -p sight/{claims,parts,done} checks; [ -e sight/net.pt ] || ln "$S/counter/run/net.pt" sight/net.pt || die net; need sight/net.pt 7969697382c42b9d
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=/vol/bitbucket/fr1226/gloria/.node/bin/node OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -e CHECKED ]; then cd code; say "checks start"; pids=()
  shard() {  # shard OUT SRC EDGE P3|G SEED : one shard of 8 pairs as registered, with the source SRC and the margin EDGE of the weight steps
    PYTHONPATH="$2:$D/code" "$PY" -c "
import runpy, sys
import porygon.v2.damage as d
assert d.__file__.startswith(sys.argv[1]), d.__file__
if sys.argv[2] != 'as it is': d.DamageFeatures.EDGE = float(sys.argv[2])
assert d.DamageFeatures.EDGE == (1 + 1e-5 if sys.argv[2] == 'as it is' else 1.0)
sys.argv = ['deep.py'] + sys.argv[3:]
runpy.run_module('scripts.netv2_ledger.deep', run_name='__main__')" "$2" "$3" --net "$D/sight/net.pt" --seed "$5" --pairs 8 --worlds 64 --depth 8 --mean --fast --foe-depth 4 --foe-net "$D/$4.pt" --first 1.0 --later 1.0 --other "$D/P4.pt" --device cuda --out "$D/checks/$1" 2> "$D/checks/$1.err" < /dev/null; }
  rm -f "$D"/checks/*
  shard old-P3.jsonl "$D/code/src" 1 P3 8292000 & pids+=($!); shard old-G.jsonl "$D/code/src" 1 G 8292500 & pids+=($!)
  shard new-P3.jsonl "$D/code/src" "as it is" P3 8292000 & pids+=($!); shard bot-P3.jsonl "$S/bot/code-best/src" "as it is" P3 8292000 & pids+=($!)
  for p in "${pids[@]}"; do wait "$p" || die "a check could not play: $(tail -qn 1 "$D"/checks/*.err | tr '\n' ' ' | cut -c1-300)"; done
  N=; for x in "$O"/*/; do [ ! -e "$x/net.pt" ] || ! cmp -s "$x/net.pt" "$D/sight/net.pt" || N=${x%/}; done; [ -n "$N" ] || die "no finished shards of this network"
  "$PY" - "$N" "$D/checks" <<'P' > "$D/checks/result.txt" 2>&1 || die "checks: $(tail -n 1 "$D/checks/result.txt")"
import gzip, json, sys
def read(p):
    r = [x for x in map(json.loads, (gzip.open if p.endswith('.gz') else open)(p, 'rt')) if x['kind'] != 'config']
    for x in r: x.pop('seconds', None)
    assert len(r) > 100, p
    return r
o, c = sys.argv[1:]
for t in ('P3', 'G'):
    a, b = read(f'{o}/done/sightsearch-{t}-0.jsonl.gz'), read(f'{c}/old-{t}.jsonl')
    assert a == b, f'{t}: with the correction off the games are not the same as before'
    print(t, len(a), 'records the same with the correction off')
a, b = read(f'{c}/new-P3.jsonl'), read(f'{c}/bot-P3.jsonl')
assert a == b, 'this program and the live source do not play the same games'
print(len(a), 'records the same as with the live source;', 'the correction changes this shard' if a != read(f'{c}/old-P3.jsonl') else 'the correction does not show in this shard')
P
  cd "$D"; touch CHECKED; say "checks passed: $(tr '\n' ';' < checks/result.txt)"
fi
cd "$D"; if [ ! -e sight/REGISTRATION.sha256 ]; then ln -sfn ../code sight/code
  "$PY" code/scripts/netv2_ledger/deep_tasks.py main7085 > sight/tasks-front.txt && tac sight/tasks-front.txt > sight/tasks-back.txt && [ "$(wc -l < sight/tasks-front.txt)" = 750 ] || die "lists"
  (cd sight && { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "registration"; say "registered: 750 shards of the incumbent"
fi
