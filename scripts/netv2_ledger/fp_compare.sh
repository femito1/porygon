#!/usr/bin/env bash
# fp_compare.sh RUN OUT.json OTHER.json... : verdict of the Foul Play run in folder RUN (504 pairs) -> OUT.json, then paired with the other verdicts (fp_verdict.py arm, fp_pair.py)
ulimit -Su hard; H=$(cd "$(dirname "$0")/.." && pwd); PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
PYTHONPATH=$H/netv2_resume_20261214:$H/research "$PY" "$H/netv2_resume_20261214/fp_verdict.py" arm "$1" 504 > "$2" || exit 1
"$PY" "$H/netv2_ledger/fp_pair.py" "$2" "${@:3}"
