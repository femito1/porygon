#!/usr/bin/env bash
# train.sh DIR : on one graphics card, when the labels are complete: the four recipes of PREREG.md, the learning curve, and DIR/student.pt = the recipe with the best gain on files 320-329.
ulimit -Su hard; D=$1; G=/vol/bitbucket/fr1226/gloria; cd "$D/train-code" || exit 1
export PYTHONPATH=$D/train-code/src:$D/train-code OMP_NUM_THREADS=2
until n=$(ls "$D/labels" | wc -l); [ "$n" -ge 340 ] || { [ "$n" -ge 334 ] && [ "$(ls "$D/labels" | grep -cE '^3[23][0-9]\.npz$')" = 20 ] && [ -e "$D/ENOUGH" ]; }; do sleep 60; done
mkdir -p "$D/nets"; echo "TRAINING $n labels $(date -uIs)" > "$D/STATUS"
fit() { [ -e "$D/nets/$1.json" ] || "$G/.venv/bin/python" -m scripts.netv2_ledger.distill2 --net "$D/net.pt" --labels "$D/labels" --files 340 --device cuda --out "$D/nets/$1.pt" "${@:2}" > "$D/nets/$1.log" 2>&1 || { echo "FAILED $1" >> "$D/STATUS"; exit 1; }; }
for p in all top; do for lr in 3e-5 1e-4; do fit "$p-$lr" --parts "$p" --lr "$lr"; done; done
"$G/.venv/bin/python" - "$D" <<'P' || exit 1
import json, shutil, sys
from pathlib import Path
d = Path(sys.argv[1])
r = {p: json.loads((d / "nets" / f"{p}.json").read_text()) for p in ("all-3e-5", "all-1e-4", "top-3e-5", "top-1e-4")}
gain = {p: max([0.0] + [c["gain"] for c in x["curve"]]) for p, x in r.items()}
best = max(gain, key=gain.get)
assert gain[best] > 0, gain
shutil.copy(d / "nets" / f"{best}.pt", d / "student.tmp")
(d / "student.tmp").rename(d / "student.pt")
(d / "CHOICE.json").write_text(json.dumps({"best": best, "gain_on_pick": gain, "final": r[best]["final"], "ce_gap_closed": r[best]["ce_gap_closed"]}, indent=1))
P
best=$("$G/.venv/bin/python" -c "import json;print(json.load(open('$D/CHOICE.json'))['best'])"); echo "CHOSEN $best $(date -uIs)" >> "$D/STATUS"
for n in 40 120; do fit "curve-$n" --parts "${best%%-*}" --lr "${best#*-}" --train-files $n; done; echo "CURVE DONE $(date -uIs)" >> "$D/STATUS"
