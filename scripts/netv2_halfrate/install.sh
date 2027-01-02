#!/usr/bin/env bash
# install.sh : makes ~/porygon-runs/halfrate on the cluster from TERAMATCH's folder: its pinned tree with this folder's scripts added, its list of opponents, links to its finished control (which is only read), and keeps the checksums of all of it.
# Run once from a folder that holds these scripts: bash install.sh. It starts nothing.
set -euo pipefail; H=$(cd "$(dirname "$0")" && pwd); R=/homes/fr1226/porygon-runs; O=$R/halfrate; TM=$R/teramatch
[ ! -e "$O/CODE" ] || { echo "already there"; exit 1; }
(cd "$TM/tree" && sha256sum -c --quiet "$TM/CODE"); [ "$(sha256sum "$TM/control/cd/final.pt" | cut -c1-16)" = 80375f5537c0fe1b ]; [ "$(sha256sum "$TM/control.pt" | cut -c1-16)" = a99f350ed3659e31 ]
mkdir -p "$O"; rm -rf "$O/tree"; cp -r "$TM/tree" "$O/tree"; find "$O/tree" -name __pycache__ -prune -exec rm -rf {} +; mkdir -p "$O/tree/scripts/netv2_halfrate"; cp "$H"/{train,eval,rehearse}.sh "$H"/{budget,score}.py "$H/PREREG.md" "$O/tree/scripts/netv2_halfrate/"
cp "$TM/POOL" "$O/POOL"; ln -sfn ../teramatch/control "$O/control"; ln -sfn ../teramatch/control.pt "$O/control.pt"
(cd "$TM" && find control control.pt tree POOL CODE TIME START -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum) > "$O/CONTROL.sha256"  # what must be kept for this comparison
cmp "$R/noaux/CONTROL.sha256" "$O/CONTROL.sha256" || { echo "the control is not what it was for NOAUX"; exit 1; }
(cd "$O/tree" && find . -type f ! -path '*__pycache__*' | sort | xargs sha256sum) > "$O/CODE.tmp" && mv "$O/CODE.tmp" "$O/CODE"
grep -vxFf "$TM/CODE" "$O/CODE" | awk '{print "new in the tree:", $2}'; echo "installed: code $(sha256sum "$O/CODE" | cut -c1-16), $(wc -l < "$O/CONTROL.sha256") files of the control, opponents $(sha256sum "$O/POOL" | cut -c1-16)"
