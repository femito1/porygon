#!/usr/bin/env bash
# setup.sh NAME : the program of MOVES with the files of new-NAME/ over it -> code-NAME
cd ~/porygon-runs/deduce || exit 1; n=$1; [ ! -e code-$n ] || { echo "code-$n is there"; exit 1; }
cp -r ../moves/code code-$n.tmp && cp -r new-$n/scripts code-$n.tmp/ && find code-$n.tmp -name __pycache__ -prune -exec rm -r {} + && mv code-$n.tmp code-$n
for f in P3 P4 G net; do [ -e $f.pt ] || ln ../moves/$f.pt $f.pt; done; ls; (cd code-$n; find scripts/netv2_deduce scripts/netv2_ledger fastenv/js src/porygon/v2 -type f | sort | xargs sha256sum | sha256sum)
