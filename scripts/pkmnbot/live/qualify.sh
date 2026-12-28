# qualify.sh : login node. The bot leaves after its battle; timing test of several battles at once with the bot offline (limits: lanes_gate.py); then SIGHT plays, whatever the test says. Never two bots at once.
ulimit -Su hard; D=$HOME/porygon-runs/bot; B=/vol/bitbucket/fr1226/porygon-ws-netv2/pkmnbot; J=1597565; . $D/common.sh; cd $D/code-best || exit 1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $D/STATUS; }
on() { srun --jobid=$J --overlap -N1 -n1 -c4 --mem=0 --gres=gpu:1 -J lanestest bash $D/step.sh "$@" </dev/null 2>/dev/null; }
gate() { $PORYGON_PYTHON scripts/pkmnbot/lanes_gate.py gate $D/time/$1/summary.json $D/time/$2/summary.json $3; }
rate() { $PORYGON_PYTHON -c "import json,sys; print(json.load(open(sys.argv[1]))['battles_an_hour'])" $D/time/$1/summary.json; }
until [ -e $D/NETS ]; do sleep 5; done; rm -f $D/LANES $D/OLD_CODE
until [ -e $D/CODE2 ]; do sleep 5; done
r=$(srun --jobid=$J --overlap -N1 -n1 -c1 --mem=100M -J stopbot bash -c 'ulimit -Su hard; p=$(pgrep -u $(id -u) -f "^bash .*/code-best/scripts/pkmnbot/run.sh"); [ -n "$p" ] || { echo none; exit; }; kill -TERM $p
 for i in $(seq 400); do pgrep -u $(id -u) -f "^bash .*/code-best/scripts/pkmnbot/run.sh|^[^ ]*python -m scripts.pkmnbot.(arena|lanes)" >/dev/null || { echo gone; exit; }; sleep 3; done; echo still' </dev/null 2>/dev/null)
say "the trial's bot: ${r:-no answer}"; [ "$r" = gone ] || [ "$r" = none ] || { say "STOPPED: it is not seen gone"; exit 1; }
k=
if say "$(LANES_LIMIT=900 MOCK_ANSWERS=30 on smoke time 4 1 0)" && grep -q "^COMPLETE" $D/time/smoke.txt; then :; else say "STOPPED: the smoke test is not clean, see time/smoke.txt; SIGHT plays with the trial's code"; touch $D/OLD_CODE; exec bash $B/start-in-job.sh $J; fi
say "$(on one time 64 1 0)"; say "$(on three time 64 3 3)"; g=$(gate one three 3); say "three at once: ${g:-no answer} ($(rate one) and $(rate three) battles an hour)"
if [ "$g" = PASS ]; then k=3; say "$(on five time 64 5 5)"; g=$(gate one five 5); say "five at once: ${g:-no answer} ($(rate five) battles an hour)"
  [ "$g" = PASS ] && $PORYGON_PYTHON -c "import sys; sys.exit(not float(sys.argv[1]) >= 1.2 * float(sys.argv[2]))" "$(rate five)" "$(rate three)" && k=5; fi
if [ -n "$k" ]; then LANES_LIMIT=900 MOCK_ANSWERS=30 on alone time 4 1 $k > $D/time/alone.out; say "$(cat $D/time/alone.out) (one battle at a time with $k workers)"; grep -q "^COMPLETE" $D/time/alone.txt && echo $k > $D/LANES || say "one battle with $k workers is not clean: starts without workers"; fi
m=$(sort -n $D/time/${k:+five.mem} $D/time/three.mem $D/time/one.mem 2>/dev/null | tail -n 1 | cut -d' ' -f1); echo "$(( (${m:-8000} * 3 / 2 + 1023) / 1024 > 12 ? (${m:-8000} * 3 / 2 + 1023) / 1024 : 12 ))G" > $D/MEM
say "QUALIFIED ${k:-none}; the bot starts with $(cat $D/LANES 2>/dev/null || echo no) workers and $(cat $D/MEM) of memory"
exec bash $B/start-in-job.sh $J
