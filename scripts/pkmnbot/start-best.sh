# Porygon on pkmn.bot: the search that scored 71.0% against Foul Play (MIX after the importer fixes, council/fpreplay4-20261218) in every battle. Needs the
# graphics card. Its record counts from its first battle (START-BEST in live/). Same settings as in that test, but 19 s instead of 30: the arena gives 45 s for a decision.
# Usage: start-best.sh [--check]
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; export ARENA_ENV=$HOME/.config/porygon/pkmnbot.env ARENA_OUT=$B/live
exec bash $B/code-best/scripts/pkmnbot/run.sh $B/net.pt --deep "$(cat $B/code-best/scripts/pkmnbot/best.json)" "$@"
