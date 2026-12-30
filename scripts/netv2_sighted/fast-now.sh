#!/bin/bash
# fast-now.sh : inside job 1604209 on hopper. Codex astra's fifth decision (2026-12-30): after the next regular checkpoint is safe and its evaluation has ended, the main training starts again in the same job with the faster code. Any doubt: it is left alone.
set -u; ulimit -Su hard; J=1604209 L=/tmp/ws-netv2-1604209 D=$HOME/porygon-runs/sighted PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python R=/vol/bitbucket/fr1226/porygon-ws-netv2/runs/r1 MIN=${1:-6990000000}
say() { echo "$(date -u +%T) $*"; }; no() { say "LEFT ALONE: $*"; exit 1; }
pat="^$PY -u -m porygon.v2.train .*--run-dir $L/run/G9q"
[ "$SLURM_JOB_ID" = $J ] && [ "$(hostname -s)" = hopper ] || no "wrong place"
for i in $(seq 80); do c=$(ls $D/ckpt/ckpt_*.pt | tail -n 1); n=$(basename "$c" .pt); n=$((10#${n#ckpt_})); [ $n -ge $MIN ] && break; sleep 10; done; [ $n -ge $MIN ] || no "no checkpoint"
s=$($PY -c "import sys, torch; k = torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(k['counters']['steps'], ' '.join(sorted(k)))" "$c") || no "cannot read $c"; [ "${s%% *}" = $n ] || no "$c says $s"; cmp -s "$c" "$L/run/G9q/checkpoints/$(basename "$c")" || no "the copy differs"; say "checkpoint $n on the home disk, whole; holds: ${s#* }"
t=$(echo $n | sed ':a;s/\B[0-9]\{3\}\>/,&/;ta'); for i in $(seq 60); do grep -q "\[eval @ $t\]" $L/run/stdout.log && break; sleep 10; done; grep "\[eval @ $t\]" $L/run/stdout.log || no "the evaluation at $t has not ended"
p=$(pgrep -u "$(id -u)" -f "$pat"); [ "$(wc -w <<< "$p")" = 1 ] || no "trainers: $p"; w=$(ps -o ppid= -p "$p" | tr -d ' '); grep -q "slurm_script" "/proc/$w/cmdline" || no "parent $w"; [ ! -e $L/DEADLINE ] || no deadline
[ -e $D/FAST ] && [ ! -e $D/fast-attempt ] && [ ! -e $D/fast-verdict.json ] || no "FAST is not ready"
(cd $D/src-fast && md5sum --quiet -c <<< "767e239e86ede9a7decb5f4dee04fc2d  porygon/v2/train.py
28d930275f4695164c52665c59d8c47a  porygon/v2/stacked.py
71df344037f2fa051d7e2e870af77f11  porygon/v2/fastpool.py
3cc77a97a9866acadec050c4fd3c51ff  porygon/fastenv_v2.py
87774844470b363cfbcf5f9e05973868  porygon/v2/damage.py") || no "src-fast differs"
m=$(ls -d $R/*-$J)/G9q/pool; want=$({ ls $m; ls $D/pool; } | grep -E '^[0-9]+\.pt$' | sort -u); have=$(ls $L/run/G9q/pool | grep -E '^[0-9]+\.pt$' | sort); [ "$(wc -w <<< "$want")" -ge 2519 ] || no "the list of opponents has $(wc -w <<< "$want")"
miss=$(comm -23 <(echo "$want") <(echo "$have")); [ -z "$miss" ] || no "missing opponents: $miss"
bad=$($PY -c "import sys, zipfile, pathlib; print(*[f.name for f in pathlib.Path(sys.argv[1]).rglob('*.pt') if not zipfile.is_zipfile(f)])" $L/run/G9q/pool); [ -z "$bad" ] || no "unreadable opponents: $bad"; [ "$(ls $L/run/G9q/pool/frozen | wc -l)" = 14 ] || no "frozen"
echo "$(date -u +%T) opponents: $(wc -w <<< "$have") here, $(wc -w <<< "$want") in $m and $D/pool, missing: none (checked before a restart in place)" >> $L/run/train.log; tail -n 1 $L/run/train.log
touch $L/restart || no "flag"; say "SIGINT to $p"; kill -INT "$p"
for i in $(seq 60); do sleep 3; q=$(pgrep -u "$(id -u)" -f "$pat"); [ -n "$q" ] && [ "$q" != "$p" ] && break; done; say "trainer now: $q"; [ -n "$q" ] && [ "$q" != "$p" ] || { say "NO NEW TRAINER"; tail -n 5 $L/run/stdout.log | cut -c1-300; exit 1; }
touch $R/restart && say "flag armed again: a crash starts the proven code in this job" || say "FLAG NOT ARMED"
sleep 5; tr '\0' ' ' < /proc/$q/cmdline; echo; tr '\0' '\n' < /proc/$q/environ | grep ^PYTHONPATH; cat $D/fast-attempt; tail -n 3 $L/run/train.log
for i in $(seq 40); do sleep 10; [ "$(grep -c ' upd ' <(tail -n 30 $L/run/stdout.log | sed -n '/v2 trainer/,$p'))" -ge 2 ] && break; done; tail -n 6 $L/run/stdout.log | cut -c1-330; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
