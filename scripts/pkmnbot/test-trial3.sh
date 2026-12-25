# test-trial3.sh [GAMES]: TRIAL 3's program before it goes online: both arms against the local mock arena (fake token; a dropped connection every 31st request, every 23rd answer refused twice, the
# simulator of a random arm killed every 25 s, so that its search fails and the raw network of that arm moves), then recorded games with the sighted network
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; cd $B/trial3/code-best; O=$(mktemp -d); P=$((20000 + RANDOM % 9000)); D=$(cat scripts/pkmnbot/best.json)
printf 'ARENA_BOT_NAME=testbot\nARENA_BOT_TOKEN=pka_fake_test\n' > $O/env; chmod 600 $O/env
export PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARENA_WS=ws://127.0.0.1:$P PYTHONDONTWRITEBYTECODE=1
ARENA_BOT_NAME=testbot ARENA_BOT_TOKEN=pka_fake_test MOCK_REFUSE=23 timeout 1500 $PORYGON_PYTHON scripts/pkmnbot/mock_arena.py $P ${1:-10} 31 > $O/mock.log 2>&1 & M=$!
sleep 2; ARENA_ENV=$O/env timeout 1520 $PORYGON_PYTHON -m scripts.pkmnbot.arena $B/net.pt --results $O/r.jsonl --trial trial-3 --arms "$(cat scripts/pkmnbot/trial3-arms.json)" > $O/bot.log 2>&1 & A=$!
while kill -0 $M 2>/dev/null; do sleep 25; q=$(pgrep -f "scripts.pkmnbot.arena $B/net.pt --results $O/" | tail -n 1); h=$(pgrep -P "${q:-0}" node | shuf -n 1); [ -z "$h" ] || kill -9 $h; done
wait $M; kill $A; sleep 2; kill -9 $A 2>/dev/null; tail -n 14 $O/mock.log; grep "^.* arm " $O/bot.log; grep -c "search failed" $O/bot.log; grep -v "starts\|logged in\|search failed" $O/bot.log | tail -n 25 | cut -c1-250; cut -c1-300 $O/r.jsonl
timeout 1500 $PORYGON_PYTHON -m scripts.pkmnbot.replay_deep $B/sight.pt $B/live/streams ${2:-12} femito-porygon "$D"; rm -r "${O:?}"
