# test-lanes.sh rough|time BATTLES PARALLEL LANES [ONLY] : several battles at once (lanes.py) against the local mock arena (fake token), both arms of TRIAL 3.
# rough: a dropped connection every 61st request, every 23rd answer refused twice, a random search worker or one of its simulators killed every 20 s. time: nothing goes wrong, the other side takes
# MOCK_FOE_S seconds a turn (default 0: as many searches at once as there can be). Told are the answer times by arm; lanes_gate.py holds two runs against the limits (LANES_KEEP/summary.json). ONLY: battles of this arm alone (every lane busy with one arm).
# LANES_TRIAL=trial-4:live,main LANES_ARMS=FILE LANES_NET=FILE: another trial, its arms and its first network.
# LANES_SMALL=1: networks on the processor and 8 worlds instead of 64, to test the logic without a graphics card.
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; cd "$(dirname "$0")/../.."; O=$(mktemp -d /tmp/lanes.XXXX); P=$((20000 + RANDOM % 9000)); K=${LANES_KEEP:-}
printf 'ARENA_BOT_NAME=testbot\nARENA_BOT_TOKEN=pka_fake_test\n' > $O/env; chmod 600 $O/env; ln -s ${LANES_NET:-$B/net.pt} $O/net.pt  # a path of this test alone: its workers are told from anybody else's by it
export PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARENA_WS=ws://127.0.0.1:$P PYTHONDONTWRITEBYTECODE=1 MOCK_TRIAL=${LANES_TRIAL:-trial-3:live,sight} MOCK_PARALLEL=$3 ${5:+MOCK_ONLY=$5}
if [ $1 = rough ]; then export MOCK_REFUSE=23 MOCK_CODES=1012,4003,1006; drop=61; else export MOCK_FOE_S=${MOCK_FOE_S:-0} MOCK_SEED=${MOCK_SEED:-91227} MOCK_ANSWERS=${MOCK_ANSWERS:-1000}; drop=0; fi  # time: the same games in every run, as many of each arm, and more until both have 1,000 answers
ARENA_BOT_NAME=testbot ARENA_BOT_TOKEN=pka_fake_test timeout ${LANES_LIMIT:-7200} $PORYGON_PYTHON scripts/pkmnbot/mock_arena.py $P $2 $drop > $O/mock.log 2>&1 & M=$!
arms=$(cat ${LANES_ARMS:-scripts/pkmnbot/trial3-arms.json}); [ -z "${LANES_SMALL:-}" ] || arms=$(sed 's/"cuda"/"cpu"/g; s/"worlds": 64, "chunk": 64/"worlds": 8, "chunk": 8/g' <<< "$arms")
extra=(); [ $4 = 0 ] || extra=(--lanes $4)
sleep 2; ARENA_ENV=$O/env timeout $((${LANES_LIMIT:-7200} + 20)) $PORYGON_PYTHON -m scripts.pkmnbot.arena $O/net.pt --results $O/r.jsonl --trial ${MOCK_TRIAL%%:*} --arms "$arms" "${extra[@]}" > $O/bot.log 2>&1 & A=$!
while kill -0 $M 2>/dev/null; do sleep 5; n=$((${n:-0} + 1)); [ $1 = rough ] && [ $n -ge 12 ] && [ $((n % 4)) = 0 ] || continue
  py=$(pgrep -P $A) && h=$(pgrep -P "$py" -f "scripts.pkmnbot.lanes.*$O/net.pt" | shuf -n 1) && [ -n "$h" ] || continue  # only children of this test's own client
  [ $((RANDOM % 3)) = 0 ] || h=$(pgrep -P "$h" node | shuf -n 1); [ -z "$h" ] || { kill -9 $h; killed=$((${killed:-0} + 1)); }; done
wait $M; py=$(pgrep -P $A); kill $A 2>/dev/null; sleep 4; kill $A 2>/dev/null; sleep 2; [ -z "$py" ] || ! grep -qs "$O/net.pt" /proc/$py/cmdline || kill -9 $py; sleep 1  # the second TERM: quit at once
echo "== $* on $(hostname -s) ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)); killed ${killed:-0}"; tail -n $([ -n "$K" ] && echo 40 || echo 4) $O/mock.log
grep " arm \|search workers\|ready" $O/bot.log; echo "search failed $(grep -c 'search failed' $O/bot.log), raw failed $(grep -c 'raw network failed' $O/bot.log), workers renewed $(grep -c 'started again' $O/bot.log)"
grep -v "starts$\|logged in\| against \|started again" $O/bot.log | cut -d' ' -f2- | sed 's/battle-gen9randombattle-[0-9]* turn [0-9]*/B/' | sort | uniq -c | sort -rn | head -n 12 | cut -c1-230
$PORYGON_PYTHON scripts/pkmnbot/lanes_gate.py sum $O/mock.log $O/r.jsonl $2 $O/summary.json; rc=$?
left=$(pgrep -f "scripts.pkmnbot.(lanes|arena).*$O/" | wc -l); [ $left = 0 ] && [ $rc = 0 ] && echo "COMPLETE, nothing left behind" || { rc=1; echo "NOT COMPLETE or $left processes left behind"; }
[ $rc = 0 ] || { K=${K:-$HOME/lanes-failed-$(date +%H%M%S)}; echo "the logs: $K"; tail -n 25 $O/mock.log; }; [ -z "$K" ] || cp -r $O $K; rm -r "${O:?}"; exit $rc
