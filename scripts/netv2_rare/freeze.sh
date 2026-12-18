# freeze.sh DIR... : the label set for the fork. Each roots-*.jsonl in DIR is copied up to its last complete line into $D/labels-frozen/ (DIRNAME-FILE),
# after checks of its config line: label net = S (sha prefix), --pick critic, --pairs 8. LABELS.txt lists the frozen copies with their sha (run_fork.sh checks it).
set -eu
B=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$B/council/rare-20261218; S_SHA=90743d7fd5803e2a
[ -e "$D/LABELS.txt" ] && { echo "LABELS.txt exists: frozen already"; exit 1; }
mkdir -p "$D/labels-frozen"; : > "$D/LABELS.tmp"
for dir in "$@"; do
  for f in "$dir"/roots-*.jsonl; do
    out=$D/labels-frozen/$(basename "$dir")-$(basename "$f")
    head -n 1 "$f" | /vol/bitbucket/fr1226/gloria/.venv/bin/python -c "
import json, sys; c = json.loads(sys.stdin.readline())
assert c['kind'] == 'config' and c['sha'].startswith('$S_SHA') and c['pick'] == 'critic' and c['pairs'] == '8', c" || { echo "bad config: $f"; exit 1; }
    n=$(grep -c '' "$f"); tail -c 1 "$f" | od -An -c | grep -q '\\n' || n=$((n - 1))  # drop a last line still being written
    head -n "$n" "$f" > "$out.tmp" && mv "$out.tmp" "$out"
    echo "$out $(sha256sum "$out" | cut -c1-16) $(grep -c '"kind": "root"' "$out")" >> "$D/LABELS.tmp"
  done
done
awk '{print $1, $2}' "$D/LABELS.tmp" > "$D/LABELS.txt"; echo "frozen $(wc -l < "$D/LABELS.txt") files, $(awk '{s += $3} END {print s}' "$D/LABELS.tmp") roots"; rm -f "$D/LABELS.tmp"
