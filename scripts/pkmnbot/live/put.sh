# put.sh SOURCE TARGET : brings a small file onto the shared disk as soon as it takes one, whole or not at all
ulimit -Su hard; i=0; until i=$((i + 1)); t=$(dirname "$2")/.put-$$-$i; cp "$1" "$t" 2>/dev/null && cmp -s "$1" "$t" && mv "$t" "$2" && cmp -s "$1" "$2"; do rm -f "$t"; sleep 2; done; echo "$(date -u +%FT%TZ) $2 in place (try $i)" >> ~/porygon-runs/bin/put.log
