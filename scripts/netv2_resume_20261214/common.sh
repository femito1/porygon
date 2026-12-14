set -euo pipefail
ulimit -Su hard
D=$1
B=/vol/bitbucket/fr1226; G=$B/gloria; P=$B/porygon-ws-fastenv; N=$B/porygon-ws-netv2; PY=$G/.venv/bin/python
S=$(mktemp -d /tmp/porygon-resume-${D##*/}.XXXXXX)
echo "$S" > "$D/SCRATCH"; echo "$SLURM_JOB_ID.$SLURM_STEP_ID" > "$D/STEP"; date -u +%FT%TZ > "$D/STARTED"; echo RUNNING > "$D/STATUS"
trap 'rc=$?; if ((rc)); then echo "FAILED exit $rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
fin() { date -u +%FT%TZ > "$D/FINISHED"; echo COMPLETE > "$D/STATUS"; }
(cd "$D" && sha256sum -c SOURCE.sha256)
tar -xzf "$D/source.tar.gz" -C "$S"
cp "$P/nets/g9q-cd-2035.04M.pt" "$S/focal.pt"; cp "$P/nets/g9q-cd-605.04M.pt" "$S/g9q-605.pt"
(cd "$S" && printf '%s\n' 'de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6  focal.pt' \
 'b7957be4c74dd37fc41892706c250d47f6a110558621e7f813e0ad9a9124001b  g9q-605.pt' | sha256sum -c -)
export PATH="$G/.node/bin:$PATH" PORYGON_NODE="$G/.node/bin/node" PORYGON_PS="$P/ps-2026-11"
export SPD_FASTENV_JS="$S/fastenv/js" PYTHONPATH="$S/src:$S" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
