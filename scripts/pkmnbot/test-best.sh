# test-best.sh [GAMES]: start-best.sh's search before it goes online: the arena client against the local mock arena (fake token; dropped connections, refused answers), then recorded games
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; cd $B/code-best; O=$(mktemp -d); P=$((20000 + RANDOM % 9000)); D=$(cat scripts/pkmnbot/best.json)
printf 'ARENA_BOT_NAME=testbot\nARENA_BOT_TOKEN=pka_fake_test\n' > $O/env; chmod 600 $O/env
export PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARENA_WS=ws://127.0.0.1:$P PYTHONDONTWRITEBYTECODE=1
ARENA_BOT_NAME=testbot ARENA_BOT_TOKEN=pka_fake_test MOCK_REFUSE=23 timeout 1500 $PORYGON_PYTHON scripts/pkmnbot/mock_arena.py $P ${1:-6} 31 > $O/mock.log 2>&1 & M=$!
sleep 2; ARENA_ENV=$O/env timeout 1520 $PORYGON_PYTHON -m scripts.pkmnbot.arena $B/net.pt --results $O/r.jsonl --deep "$D" > $O/bot.log 2>&1 & A=$!
wait $M; kill $A; sleep 2; kill -9 $A 2>/dev/null; tail -n 12 $O/mock.log; grep -v "starts\|logged in" $O/bot.log | tail -25; cut -c1-500 $O/r.jsonl
timeout 1500 $PORYGON_PYTHON -m scripts.pkmnbot.replay_deep $B/net.pt $B/live/streams ${2:-12} femito-porygon "$D"
