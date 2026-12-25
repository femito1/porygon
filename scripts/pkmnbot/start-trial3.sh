# Porygon on pkmn.bot, TRIAL 3 (TRIAL3-PREREG.md): half the battles with the live network, half with the one that sees its own Tera types; the same search. Needs the graphics card.
# The folder is called trial3/code-best so that the scripts that stop the bot for a move find it. Usage: start-trial3.sh [--check]
ulimit -Su hard; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; export ARENA_ENV=$HOME/.config/porygon/pkmnbot.env ARENA_OUT=$B/live
[ "$(sha256sum < $B/net.pt | cut -c1-16) $(sha256sum < $B/sight.pt | cut -c1-16)" = "363404a17d7a2527 7969697382c42b9d" ] || { echo "not the registered networks"; exit 1; }
C=$B/trial3/code-best; exec bash $C/scripts/pkmnbot/run.sh $B/net.pt --trial trial-3 --arms "$(cat $C/scripts/pkmnbot/trial3-arms.json)" "$@"
