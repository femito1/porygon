#!/usr/bin/env bash
# The deployed network against PSBot's app with search, three matches side by side (PREREG.md, amendment of 2026-12-15).
source "$(dirname "$1")/common.sh"; FP=$B/porygon-ws-netv2/council/fpdeploy-20261215
A=$S/assets; F=$B/foul-play; mkdir "$A" "$S/code" "$S/upstream" "$S/foul-play"
tar -xzf "$D/psbot-assets.tar.gz" -C "$A"
printf '%s  %s\n' \
 eb2e5f9002a590d2f486623f7112d62d13d0d47dcc7a60fda1d8b3b2875ff9ea "$A/learner_update_024381.pt" \
 1461d2c4acd145a617b96e0a026ee45d9eb9ca9e1d72eefa1f27f4a78444142f "$A/showdown.tar.gz" \
 7965d8b335b716f7d7e146fa93ad787160b65bd07a208ecd4bfaabc8d40e50d2 "$G/.engine-gen9/poke_engine/poke_engine.cpython-312-x86_64-linux-gnu.so" \
 6a4b6fc8391d334e252001d8a48ec383159a7ccfdcab23830ab6def00aab793c "$D/gen9randombattle.json" | sha256sum -c -
for item in porygon:code psbot-app:upstream foul-play:foul-play; do tar -xzf "$D/${item%%:*}-source.tar.gz" -C "$S/${item#*:}"; done
mkdir -p "$S/foul-play/fp/data/pkmn_sets_cache"; cp "$D/gen9randombattle.json" "$S/foul-play/fp/data/pkmn_sets_cache/"
for k in 0 1 2; do
  mkdir "$S/server-$k"; tar -xzf "$A/showdown.tar.gz" -C "$S/server-$k"; ln -s "$G/.showdown-eval/node_modules" "$S/server-$k/node_modules"
  mkdir -p "$S/server-$k/logs/"{repl,chat,modlog} "$S/server-$k/databases"
done
cat > "$S/fp-python" <<W
#!/usr/bin/env bash
export PYTHONPATH="$G/.engine-gen9:$G/src"
exec "$F/.venv-gen9/bin/python" "\$@"
W
chmod u+x "$S/fp-python"
export PYTHONPATH="$S/code/src" PORYGON_PYTHON="$PY" FOULPLAY_DIR="$S/foul-play" FOULPLAY_PYTHON="$S/fp-python" PSBOT_DEPS="$A/deps"
install -m 600 "$S/focal.pt" "$S/net.pt"
cd "$S/code"
run() {  # SHARD PAIRS SEED LABEL HOURS; the exit status goes to LABEL.rc, so one broken match cannot end the lane without a verdict
  local rc=0
  PORYGON_PS="$S/server-$1" timeout -k 120 "$5h" bash scripts/bench_psbot_search.sh "$S/upstream/app" "$A/learner_update_024381.pt" "$S/net.pt" \
    "$S/$4" "$2" "$3" 88000 "porygon-psbot-$4" > "$S/$4-run.log" 2>&1 < /dev/null || rc=$?
  echo $rc > "$S/$4.rc"
}
keep() { (cd "$S" && tar -czf "$D/$1.tar.gz" $(ls -d "$1"-*)) || echo "archive of $1 failed; its files are in $S" | tee -a "$D/problems.txt" || true; }  # never costs a verdict
echo WAITING > "$D/STATUS"
# Only the final verdict of FPDEPLOY chooses the network; without one nothing is played.
until [ "$(cat "$FP/STATUS")" = COMPLETE ] && [ -s "$FP/DECISION.json" ]; do sleep 60; done
install -m 600 "$FP/DECISION.json" "$D/DECISION.json"
net=$("$PY" "$D/pool.py" network "$D/DECISION.json")
case $net in
  new) sha=363404a17d7a25278196abe9b08306a19fb118f5f75dca00fd1dc1d197f5f834 ;;
  old) sha=de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6 ;;
  *) exit 1 ;;
esac
install -m 600 "$FP/$net.pt" "$S/net.pt"; echo "$sha  $S/net.pt" | sha256sum -c -
echo "$net $sha" > "$D/NETWORK"
# Excluded check at the real budget and the real load: PSBot must finish its searches in time before a registered game is played.
left=$(squeue -h -j "$SLURM_JOB_ID" -o %L)
secs=$("$PY" -c 'import sys; d, _, t = sys.argv[1].rpartition("-"); v = [int(x) for x in t.split(":")]; print(int(d or 0) * 86400 + sum(x * 60 ** i for i, x in enumerate(reversed(v))))' "$left")
((secs > 10 * 3600)) || { echo "only $left left in the allocation; no registered game played" >&2; exit 1; }
echo SMOKE > "$D/STATUS"
for k in 0 1 2; do run $k 2 8264939 smoke-$k 1 & sleep 20; done; wait
keep smoke
"$PY" "$D/pool.py" match "$S" 2 smoke-0 smoke-1 smoke-2 > "$D/SMOKE.json"
echo PLAYING > "$D/STATUS"
for k in 0 1 2; do run $k 128 $((8264940 + k)) deploy-$((8264940 + k)) 8 & sleep 20; done; wait
ok=COMPLETE; "$PY" "$D/pool.py" match "$S" 128 deploy-8264940 deploy-8264941 deploy-8264942 > "$D/VERDICT.json.tmp" || ok="VOID see VERDICT.json"
[ -s "$D/VERDICT.json.tmp" ]; mv "$D/VERDICT.json.tmp" "$D/VERDICT.json"
date -u +%FT%TZ > "$D/FINISHED"; echo "$ok" > "$D/STATUS"; trap - EXIT; keep deploy
