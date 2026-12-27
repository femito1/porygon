#!/usr/bin/env bash
# bash deep_worker.sh DIR PHASE N_CUDA N_CPU : workers on this node go through DIR/tasks-PHASE.txt (DEEP-PREREG.md), N_CUDA of them on its graphics card (a T4 holds 15). Allow 2 GB of memory each.
# The N_CPU workers without a card take only the cheap arms, BASE and D1, from the end of the list.
# mkdir claims/NAME is the lock; a shard is checked and then renamed into done/ in one step. A shard that fails twice is released for another node, and a worker stops after
# 3 such shards in a row, so a broken node cannot use up the list. The list is gone through until every shard is done or claimed.
set -uo pipefail
ulimit -Su hard
D=$(realpath "$1"); PHASE=$2; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 || { echo "$(hostname) bad registration" >> "$D/problems.txt"; exit 1; }
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/deep.XXXX) && [ -d "$S" ] || exit 1
cp net.pt "$S/net.pt"; cd code
put() {  # put FILE NAME : packed here, copied under a name that only this worker uses, read back, and only then renamed into done/. A full disk is waited out: the games are kept on this machine meanwhile
  local z=$1.gz p="$D/parts/$2.$(hostname -s).$BASHPID.gz"
  gzip -nc "$1" > "$z" || return 1
  until cp "$z" "$p" 2>/dev/null && cmp -s "$z" "$p"; do rm -f "$p"; [ ! -e "$D/done/$2.jsonl.gz" ] || break; sleep "${PUT_WAIT:-120}"; done
  [ ! -e "$p" ] || mv -n "$p" "$D/done/$2.jsonl.gz"; rm -f "$z" "$p"; [ -e "$D/done/$2.jsonl.gz" ]
}
one() {  # DEVICE NAME MODULE SEED PAIRS ARGS...
  local dev=$1 name=$2 module=$3 seed=$4 pairs=$5 f; shift 5
  f=$(mktemp -u "$S/$name.XXXX")
  if timeout -k 60 21600 nice -n 19 "$PY" -m "scripts.netv2_ledger.$module" --net "$S/net.pt" --seed "$seed" --pairs "$pairs" "$@" --device "$dev" --out "$f" 2> "$f.err" < /dev/null &&
     "$PY" scripts/netv2_ledger/deep_score.py check "$f" "$name" "$D/net.pt" 2>> "$f.err" && put "$f" "$name"; then
    rm -f "$f" "$f.err"; return 0
  fi
  { echo "$(date -u +%FT%TZ) $(hostname) $dev $name failed"; tail -n 4 "$f.err"; } >> "$D/problems.txt"; rm -f "$f" "$f.err"; return 1
}
loop() {
  local dev=$1 line name took=1 bad=0
  while ((took)); do
    took=0
    while read -r line; do
      [ -e "$D/STOP-$PHASE" ] && return
      [[ $dev == cpu && $line != *-BASE-* && $line != *-D1-* ]] && continue
      name=${line%% *}
      [ -e "$D/done/$name.jsonl.gz" ] && continue
      mkdir "$D/claims/$name" 2>/dev/null || continue
      echo "$(hostname) $(date -u +%FT%TZ)" > "$D/claims/$name/who"; took=1
      if one "$dev" $line || { sleep 60; one "$dev" $line; }; then bad=0; continue; fi
      rm -r "${D:?}/claims/${name:?}"; ((++bad >= 3)) && return
    done < <(if [[ $dev == cpu ]]; then tac "$D/tasks-$PHASE.txt"; else cat "$D/tasks-$PHASE.txt"; fi)
  done
}
for ((w = 0; w < $3; w++)); do loop cuda & sleep 2; done
for ((w = 0; w < $4; w++)); do loop cpu & sleep 1; done
wait
rm -rf "${S:?}"
