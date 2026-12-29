#!/bin/bash
# moves the state of SIGHT's reference games to the home disk (copies; the old folder stays) and queues the rest
set -uo pipefail; ulimit -Su hard
O=/vol/bitbucket/fr1226/porygon-ws-netv2/council/sightref-20261227; D=/homes/fr1226/porygon-runs/sightref; C=/homes/fr1226/porygon-runs/counter; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
mkdir -p "$D"/run/{claims,parts,done} || exit 1
for f in G P3 P4; do [ -e "$D/$f.pt" ] || ln "$C/$f.pt" "$D/$f.pt" || exit 1; done
[ -e "$D/run/net.pt" ] || ln "$C/run/net.pt" "$D/run/net.pt" || exit 1
ln -sfn "$(readlink -f "$O/run/code")" "$D/run/code"; cp "$O/run/tasks-sightref.txt" "$O/run/REGISTRATION.sha256" "$D/run/" || exit 1
cp -p "$O"/run/done/*.jsonl.gz "$D/run/done/" && diff -rq "$O/run/done" "$D/run/done" && echo "copied: $(ls "$D/run/done" | wc -l)"
cd "$D/run" && sha256sum --check --quiet REGISTRATION.sha256 && echo "registration ok" || exit 1
export PYTHONPATH="$D/run/code/src:$D/run/code" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; T=$(mktemp -d); cd code
for p in "$O"/run/parts/*.gz; do n=$(basename "$p" .gz); [ -e "$D/run/done/$n.jsonl.gz" ] && continue
  if gzip -dc "$p" > "$T/$n" 2>/dev/null && nice -n 19 "$PY" scripts/netv2_ledger/deep_score.py check "$T/$n" "$n" "$D/run/net.pt" 2>/dev/null; then cp -p "$p" "$D/run/done/$n.jsonl.gz" && echo "complete, kept: $n"; else echo "not complete: $n"; fi
done; rm -r "$T"
cat > "$D/job.sbatch" <<'J'
#!/bin/bash
#SBATCH --job-name=ws-sightref
#SBATCH --partition=training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/homes/fr1226/porygon-runs/logs/sightref-%j.out
# SIGHT on TWIN's new seeds (scripts/netv2_twin/REFERENCE.md), state on the home disk since 2026-12-29: the full shared disk refused finished shards
D=/homes/fr1226/porygon-runs/sightref; ulimit -Su hard
exec 8> "$D/lock"; flock -n 8 || exit 1
while [ "$(ls "$D/run/done" | grep -c '^twinnew-')" -lt 750 ]; do
  for c in "$D"/run/claims/*; do [ ! -d "$c" ] || [ -e "$D/run/done/${c##*/}.jsonl.gz" ] || rm -r "${c:?}"; done  # nothing else plays here
  bash "$D/run/code/scripts/netv2_ledger/deep_worker.sh" "$D/run" sightref 15 0; sleep 120
done
echo "$(date -u +%FT%TZ) all 750" >> "$D/STATUS"
J
echo "done now: $(ls "$D/run/done" | wc -l)"; squeue -u "$USER" -h -n ws-sightref | grep -q . || sbatch "$D/job.sbatch"; sleep 5; squeue -u "$USER" -h -n ws-sightref -o "%i %T %N %r %S"
