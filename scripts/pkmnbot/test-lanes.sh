# test-lanes.sh rough|time BATTLES PARALLEL LANES [ONLY] : several battles at once (lanes.py) against the local mock arena (fake token), both arms of TRIAL 3.
# rough: a dropped connection every 61st request, every 23rd answer refused twice, a random search worker or one of its simulators killed every 20 s. time: nothing goes wrong, the other side takes
# MOCK_FOE_S seconds a turn (default 1); told are the answer times by arm. ONLY: battles of this arm alone (every lane busy with one arm).
# LANES_SMALL=1: networks on the processor and 8 worlds instead of 64, to test the logic without a graphics card.
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; cd "$(dirname "$0")/../.."; O=$(mktemp -d /tmp/lanes.XXXX); P=$((20000 + RANDOM % 9000)); K=${LANES_KEEP:-}
printf 'ARENA_BOT_NAME=testbot\nARENA_BOT_TOKEN=pka_fake_test\n' > $O/env; chmod 600 $O/env
export PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARENA_WS=ws://127.0.0.1:$P PYTHONDONTWRITEBYTECODE=1 MOCK_TRIAL=trial-3:live,sight MOCK_PARALLEL=$3 ${5:+MOCK_ONLY=$5}
if [ $1 = rough ]; then export MOCK_REFUSE=23; drop=61; else export MOCK_FOE_S=${MOCK_FOE_S:-1}; drop=0; fi
ARENA_BOT_NAME=testbot ARENA_BOT_TOKEN=pka_fake_test timeout ${LANES_LIMIT:-1500} $PORYGON_PYTHON scripts/pkmnbot/mock_arena.py $P $2 $drop > $O/mock.log 2>&1 & M=$!
arms=$(cat scripts/pkmnbot/trial3-arms.json); [ -z "${LANES_SMALL:-}" ] || arms=$(sed 's/"cuda"/"cpu"/g; s/"worlds": 64, "chunk": 64/"worlds": 8, "chunk": 8/g' <<< "$arms")
extra=(); [ $4 = 0 ] || extra=(--lanes $4)
sleep 2; ARENA_ENV=$O/env timeout $((${LANES_LIMIT:-1500} + 20)) $PORYGON_PYTHON -m scripts.pkmnbot.arena $B/net.pt --results $O/r.jsonl --trial trial-3 --arms "$arms" "${extra[@]}" > $O/bot.log 2>&1 & A=$!
while kill -0 $M 2>/dev/null; do sleep 5; n=$((${n:-0} + 1)); [ $1 = rough ] && [ $n -ge 12 ] && [ $((n % 4)) = 0 ] || continue
  h=$(pgrep -f "scripts.pkmnbot.lanes.*$B/net.pt" | shuf -n 1); [ $((RANDOM % 3)) = 0 ] || h=$(pgrep -P "${h:-0}" node | shuf -n 1); [ -z "$h" ] || { kill -9 $h; killed=$((${killed:-0} + 1)); }; done
wait $M; kill $A; sleep 3; kill -9 $A 2>/dev/null; sleep 1
echo "== $* on $(hostname -s) ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)); killed ${killed:-0}"; tail -n $((K ? 40 : 4)) $O/mock.log
grep " arm \|search workers\|ready" $O/bot.log; echo "search failed $(grep -c 'search failed' $O/bot.log), raw failed $(grep -c 'raw network failed' $O/bot.log), workers renewed $(grep -c 'started again' $O/bot.log), results $(wc -l < $O/r.jsonl)"
grep -v "starts$\|logged in\| against \|started again" $O/bot.log | cut -d' ' -f2- | sed 's/battle-gen9randombattle-[0-9]* turn [0-9]*/B/' | sort | uniq -c | sort -rn | head -n 12 | cut -c1-230
tail -n 1 $O/r.jsonl | cut -c1-500; left=$(pgrep -f "scripts.pkmnbot.lanes.*$B/net.pt" | wc -l); echo "workers left behind: $left"; [ -z "$K" ] || cp -r $O $K; rm -r "${O:?}"
