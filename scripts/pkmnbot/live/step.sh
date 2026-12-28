# step.sh NAME ARGS... : one run of test-lanes.sh on the bot's machine, with the most memory its processes held at once
ulimit -Su hard; D=$HOME/porygon-runs/bot; n=$1; shift; rm -rf "${D:?}/time/$n"; mkdir -p $D/time
(while sleep 15; do ps -u "$(id -u)" -o rss=,args= | awk '/scripts.pkmnbot.(arena|lanes)|netv2_ledger\/host/ {s += $1; c++} END {print int(s/1024), c}'; done > $D/time/$n.mem) & m=$!
cd $D/code-best && LANES_KEEP=$D/time/$n bash scripts/pkmnbot/test-lanes.sh "$@" > $D/time/$n.txt 2>&1; rc=$?; kill $m; echo "$n: rc $rc, most memory $(sort -n $D/time/$n.mem | tail -n 1) MiB, processes"; exit $rc
