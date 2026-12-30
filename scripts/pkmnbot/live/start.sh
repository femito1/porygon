# Porygon on pkmn.bot since the end of TRIAL 3 (2026-12-28): SIGHT's network (7969697382c42b9d) with the search of best.json in every battle, code of repo commit 9c8b9b0e plus the corrected weight steps in
# damage.py (e7b0d3d). Everything is on the home disk, the results and the log too: the shared one is often full. LANES (a file with one number): search workers for several battles at once, on a machine of its own. Usage: start.sh [--check]
ulimit -Su hard; D=$HOME/porygon-runs/bot; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; . $D/common.sh; export ARENA_ENV=$HOME/.config/porygon/pkmnbot.env ARENA_OUT=$D/live; mkdir -p $D/live
[[ " $* " = *" --check "* ]] || export ARENA_LOG=$D/live/bot.log
[ ! -e $D/OLD_CODE ] || exec bash $B/trial3/code-best/scripts/pkmnbot/run.sh $D/sight.pt --deep "$(cat $D/best.json)" "$@"  # the new code did not pass its smoke test
[ "$(sha256sum < $D/sight.pt | cut -c1-16) $(sha256sum < $D/P4.pt | cut -c1-16)" = "7969697382c42b9d 48926a2c88fe211a" ] || { echo "not the right networks"; exit 1; }
(cd $D/code-best && md5sum --quiet -c ../repo.md5) || { echo "the code is not what was checked"; exit 1; }
n=$(cat $D/LANES 2>/dev/null); [ "$(hostname -s)" != gpuvm33 ] || n=  # a training machine: no room for several searches
if [ -s $D/TRIAL ]; then  # one line, written by trial.sh: name of the trial, sha256 (16) of NAME-arms.json, the new arm's network file and its sha256 (16), or - - for the live one. A move to another machine goes on with it
  read -r t arms new sha < $D/TRIAL; [ "$(sha256sum < $D/$t-arms.json | cut -c1-16)" = "$arms" ] && { [ "$new" = - ] || [ "$(sha256sum < $D/$new | cut -c1-16)" = "$sha" ]; } || { echo "not the registered arms of $t"; exit 1; }
  exec bash $D/code-best/scripts/pkmnbot/run.sh $D/sight.pt --trial $t --arms "$(cat $D/$t-arms.json)" ${n:+--lanes $n} "$@"
fi
exec bash $D/code-best/scripts/pkmnbot/run.sh $D/sight.pt --deep "$(cat $D/best.json)" ${n:+--lanes $n} "$@"
