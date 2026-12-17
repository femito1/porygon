# Porygon on pkmn.bot, TRIAL 2 (TRIAL2-PREREG.md): MIX against FREE, half the battles each; needs the graphics card. Usage: start-trial2.sh [--check]
B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $B/common.sh; export ARENA_ENV=$HOME/.config/porygon/pkmnbot.env ARENA_OUT=$B/live
exec bash $B/code-free/scripts/pkmnbot/run.sh $B/net.pt --trial trial-2 --arms "$(cat $B/code-free/scripts/pkmnbot/trial2-arms.json)" "$@"
