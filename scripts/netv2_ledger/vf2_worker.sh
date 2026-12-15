#!/usr/bin/env bash
# bash vf2_worker.sh DIR N : N workers on this node, taking tasks from DIR/tasks/{data,probe,match}.txt until the lane ends (VALUEFIT2-PREREG.md).
# A task is one line "NAME SEED PAIRS ARGS...". mkdir claims/NAME is the lock. A finished shard is copied whole to parts/ and committed by one rename
# to PHASE/NAME, so results and dump always come from the same try and a committed shard never changes: a second commit fails. Any checked shard of a
# task is as good as another (same seed, same networks), so a commit by a worker that has lost its claim is harmless. One
# try may run 3 hours (then it is killed) and renews the claim; the coordinator frees a claim after 4, so a dead worker's task is taken up again.
set -uo pipefail
ulimit -Su hard
D=$(realpath "$1"); N=$2; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 RUNTIME.sha256 || { echo "$(hostname) bad registration" >> "$D/problems.txt"; exit 1; }
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/vf2.XXXX) && [ -d "$S" ] || exit 1
cp net.pt "$S/orig.pt"; cd code
ended() { grep -qs '^COMPLETE\|^FAILED\|^STOPPED' "$D/STATUS"; }
mine() { grep -qsx "$(basename "$S").$BASHPID_LOOP" "$D/claims/$1/who"; }  # is the claim still this loop's?
file() { if [ "$1" = orig ]; then echo "$S/orig.pt"; else echo "$D/critic-$1.pt"; fi; }
one() {  # PHASE NAME SEED PAIRS ARGS... ; each try works in a fresh directory of its own
  local phase=$1 name=$2 seed=$3 pairs=$4 rc x w part; shift 4
  w=$(mktemp -d "$S/try.XXXXXX") || return 1
  mine "$name" || return 1
  touch "$D/claims/$name"
  part=$D/parts/$name.$(basename "$S").$(basename "$w")
  local args=()
  for x in "$@"; do
    case $x in
      DUMP) args+=(--dump "$w/$name.npz") ;;
      LEAF=*) args+=(--leaf-net "$(file "${x#LEAF=}")") ;;
      PROBE=*) args+=(--probe-net "$(file "${x#PROBE=}")") ;;
      *) args+=("$x") ;;
    esac
  done
  { timeout -k 60 10800 nice -n 19 "$PY" -m scripts.netv2_ledger.honest --net "$S/orig.pt" --seed "$seed" --pairs "$pairs" "${args[@]}" --out "$w/$name.jsonl" &&
    "$PY" scripts/netv2_ledger/shard_ok.py "$D" "$w/$name.jsonl" "$seed" "$pairs" "$@" &&
    mkdir "$part" && gzip -nc "$w/$name.jsonl" > "$part/$name.jsonl.gz" &&
    { [ ! -e "$w/$name.npz" ] || cp "$w/$name.npz" "$part/"; } &&
    mv -T "$part" "$D/$phase/$name"; } 2> "$w/err" < /dev/null
  rc=$?
  if ((rc)); then { echo "$(date -u +%FT%TZ) $(hostname) $name exit $rc"; tail -n 5 "$w/err"; } >> "$D/problems.txt"; fi
  rm -rf "${w:?}"
  return $rc
}
loop() {
  local phase line name open BASHPID_LOOP=$BASHPID
  for phase in data probe match; do
    until [ -e "$D/GO-$phase" ]; do ended && return; sleep 20; done
    open=1
    while ((open)); do  # again over the list until every task has ended: a freed claim may come back
      open=0
      [ -e "$D/$phase-ok" ] && break
      while read -r line; do
        name=${line%% *}
        if [ -d "$D/$phase/$name" ] || [ -e "$D/failed/$name" ]; then continue; fi
        open=1
        mkdir "$D/claims/$name" 2>/dev/null || continue
        printf '%s\n' "$(hostname) $(date -u +%FT%TZ)" "$(basename "$S").$BASHPID_LOOP" > "$D/claims/$name/who"
        one "$phase" $line || one "$phase" $line || { mine "$name" && touch "$D/failed/$name"; }  # one retry, same seed
        ended && return
      done < "$D/tasks/$phase.txt"
      ended && return
      ((open)) && sleep 30
    done
  done
}
(while sleep 60; do touch "$D/alive/$(hostname)"; done) & beat=$!
touch "$D/alive/$(hostname)"
pids=()
for ((i = 0; i < N; i++)); do loop & pids+=($!); sleep 2; done
wait "${pids[@]}"
kill "$beat"
rm -rf "${S:?}"
