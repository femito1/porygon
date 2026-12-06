#!/usr/bin/env bash
# Reviewed one-shot gate: archive -> held evaluation -> config -> in-place trainer restart.
set -euo pipefail
C=/vol/bitbucket/fr1226/porygon-ws-netv2
D=$C/council/dense-tera-20261206
PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
BASE_SHA=1bad0410ca6a5ce59a71208d6da2eaabe436c1ad8a9235642678a4edbeb59282
[[ -n ${SLURM_JOB_ID:-} && ! -e $D/LAUNCH_ATTEMPTED && ! -e $D/CONFIG.env ]]
exec 9> "$D/launch.lock"
flock -n 9
cd "$D"
fail() { rc=$?; if ((rc)); then printf 'FAILED exit=%s\n' "$rc" > "$D/LAUNCH_FAILED"; fi; }
trap fail EXIT
sha256sum --check REVIEWED.sha256 > launch-review-check.log
sha256sum --check CODE.sha256 > launch-code-check.log
sha256sum --check PS_BUILD.sha256 > launch-ps-check.log
printf 'WAITING_FOR_ARCHIVE\n' > LAUNCH_STATUS
deadline=$((SECONDS + 10800))
until [[ -f $D/setup/RESULT.txt && -f $D/common-pool/COMPLETE ]]; do
  [[ ! -e $D/setup/FAILED && ! -e $D/common-pool/FAILED && $SECONDS -lt $deadline ]]
  sleep 30
done
[[ ! -e $D/setup/FAILED && ! -e $D/common-pool/FAILED && ! -e $D/FAILED ]]
[[ -s $D/PREREG.txt && ! -w $D/PREREG.txt && -x $D/py ]]
printf '%s  %s\n' ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3 \
  "$D/parent/ckpt_03935015913.pt" | sha256sum --check > launch-parent-check.log
"$PY" - "$D/common-pool/manifest.json" <<'PY'
import json, sys
m=json.load(open(sys.argv[1])); assert m['status']=='FROZEN-COMPLETE' and m['file_count']==1303
assert len(m['files'])==len({r['path'] for r in m['files']})==1303
PY
[[ $(sha256sum "$C/netv2.env" | cut -d' ' -f1) = "$BASE_SHA" ]]
[[ $(cat "$C/runs/g9/MODE") = g9p4 ]]
for run in r1 g9 g4r1bf; do
  for flag in INLINE_CMD INLINE_CMD.running HOLD WAIT_FOR; do [[ ! -e $C/runs/$run/$flag ]]; done
done
job=$(squeue -h -u fr1226 -n ws-netv2-g9 -t RUNNING -o %i)
[[ $job =~ ^[0-9]+$ ]]
on_target() {
  ( for var in $(compgen -e); do case $var in SLURM*) unset "$var";; esac; done
    exec srun --jobid="$job" --overlap --ntasks=1 -c 1 --mem=1G -J nv2-dtt-activate \
      "$PY" "$D/code/scripts/netv2_dense_tera/signal_trainer.py" "$job" "$@" )
}
on_target > "$D/TRAINER_PROBE.json"
pid=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$D/TRAINER_PROBE.json")
presha=$(sha256sum "$D/PREREG.txt" | cut -d' ' -f1)
mkdir -p "$D/logs"
out=$(sbatch --parsable --hold "$D/code/scripts/netv2_dense_tera/evaluate.sbatch" "$presha")
evaljob=${out%%;*}
[[ $evaljob =~ ^[0-9]+$ ]]
printf '%s\n' "$evaljob" > "$D/EVAL_JOB"
printf 'DTT_PARENT=%q\nDTT_PARENT_SHA=%q\nDTT_S0=3935015913\nDTT_POOL=%q\nDTT_POOL_SHA=%q\nDTT_PRE_SHA=%q\nDTT_PY=%q\nDTT_EVAL_JOB=%q\nDTT_PS_SHA=%q\n' \
  "$D/parent/ckpt_03935015913.pt" ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3 \
  "$D/common-pool" "$(sha256sum "$D/common-pool/manifest.json" | cut -d' ' -f1)" \
  "$presha" "$D/py" "$evaljob" "$(sha256sum "$D/PS_BUILD.sha256" | cut -d' ' -f1)" > "$D/CONFIG.env"
chmod a-w "$D/CONFIG.env" "$D/EVAL_JOB"
cfgsha=$(sha256sum "$D/CONFIG.env" | cut -d' ' -f1)
"$PY" "$D/code/scripts/netv2_dense_tera/build_env.py" --base "$D/netv2.env.base" \
  --base-sha "$BASE_SHA" --config-sha "$cfgsha" --out "$D/netv2.env.ready"
bash -n "$D/netv2.env.ready"
[[ $(sha256sum "$C/netv2.env" | cut -d' ' -f1) = "$BASE_SHA" ]]
for run in r1 g9 g4r1bf; do
  for flag in INLINE_CMD INLINE_CMD.running HOLD WAIT_FOR; do [[ ! -e $C/runs/$run/$flag ]]; done
done
cp -p "$D/netv2.env.ready" "$D/netv2.env.v25-dense-tera"
chmod a-w "$D/netv2.env.v25-dense-tera"
cp -p "$C/netv2.env" "$D/netv2.env.before"
chmod a-w "$D/netv2.env.before"
printf '%s\n' "$(date -u +%FT%T) job=$job pid=$pid eval=$evaljob" > LAUNCH_ATTEMPTED
mv "$D/netv2.env.ready" "$C/netv2.env"
printf 'densetera\n' > "$C/runs/g9/MODE.dense-new"
mv "$C/runs/g9/MODE.dense-new" "$C/runs/g9/MODE"
touch "$C/runs/g9/restart"
on_target "$pid" > "$D/TRAINER_SIGNAL.json"
printf 'RESTART_REQUESTED job=%s pid=%s eval=%s\n' "$job" "$pid" "$evaljob" > LAUNCH_STATUS
