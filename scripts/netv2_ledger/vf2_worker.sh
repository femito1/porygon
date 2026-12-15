#!/usr/bin/env bash
# bash vf2_worker.sh DIR N : N workers on this node, taking tasks from DIR/tasks/{data,match}.txt until the lane ends (VALUEFIT2-PREREG.md).
# A task is one line "NAME SEED PAIRS ARGS...". mkdir claims/NAME is the lock; done/NAME appears only after a clean exit and a complete copy.
set -uo pipefail
ulimit -Su hard
D=$(realpath "$1"); N=$2; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
cd "$D" && sha256sum --check --quiet REGISTRATION.sha256 || { echo "$(hostname) bad registration" >> "$D/problems.txt"; exit 1; }
export PYTHONPATH="$D/code/src:$D/code" PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE="$G/.node/bin/node" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
S=$(mktemp -d /tmp/vf2.XXXX); trap 'rm -rf "$S"' EXIT
cp net.pt "$S/orig.pt"; cd code
ended() { grep -qs '^COMPLETE\|^FAILED\|^STOPPED' "$D/STATUS"; }
one() {  # PHASE NAME SEED PAIRS ARGS...
  local phase=$1 name=$2 seed=$3 pairs=$4; shift 4
  local args=() dump="" critic
  while (($#)); do
    case $1 in
      DUMP) dump=$S/$name.npz; args+=(--dump "$dump") ;;
      LEAF=*) critic=${1#LEAF=}; [ "$critic" = orig ] || cp -n "$D/critic-$critic.pt" "$S/$critic.$BASHPID.pt"
              if [ "$critic" = orig ]; then args+=(--leaf-net "$S/orig.pt"); else args+=(--leaf-net "$S/$critic.$BASHPID.pt"); fi ;;
      *) args+=("$1") ;;
    esac; shift
  done
  rm -f "$S/$name.jsonl"
  nice -n 19 "$PY" -m scripts.netv2_ledger.honest --net "$S/orig.pt" --seed "$seed" --pairs "$pairs" "${args[@]}" --out "$S/$name.jsonl" 2> "$S/$name.err" < /dev/null
  local rc=$?
  if ((rc == 0)); then
    gzip -nc "$S/$name.jsonl" > "$D/$phase/.$name.gz" && mv "$D/$phase/.$name.gz" "$D/$phase/$name.jsonl.gz" || rc=1
    if [ -n "$dump" ]; then cp "$dump" "$D/$phase/.$name.npz" && mv "$D/$phase/.$name.npz" "$D/$phase/$name.npz" || rc=1; fi
  fi
  if ((rc)); then { echo "$(date -u +%FT%TZ) $(hostname) $name exit $rc"; tail -n 5 "$S/$name.err"; } >> "$D/problems.txt"; fi
  rm -f "$S/$name".* "$S"/*."$BASHPID".pt
  return $rc
}
loop() {
  local phase line name fails=0
  for phase in data match; do
    until [ -e "$D/GO-$phase" ]; do ended && return; sleep 20; done
    while read -r line; do
      name=${line%% *}
      [ -e "$D/done/$name" ] && continue
      mkdir "$D/claims/$name" 2>/dev/null || continue
      echo "$(hostname) $(date -u +%FT%TZ)" > "$D/claims/$name/who"
      # a failed task is tried once more here, with the same seed, then left for the coordinator to report
      if one "$phase" $line || one "$phase" $line; then touch "$D/done/$name"; else touch "$D/failed/$name"; fails=$((fails + 1)); ((fails < 3)) || return; fi
      ended && return
    done < "$D/tasks/$phase.txt"
  done
}
for ((i = 0; i < N; i++)); do loop & sleep 2; done
wait
