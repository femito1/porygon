#!/usr/bin/env bash
# Load time of FP16-packed against original snapshots with the production loader (SNAPSHOT-BATTLE-PARITY-RESULT.md).
set -euo pipefail
ulimit -Su hard
D=$1; N=/vol/bitbucket/fr1226/porygon-ws-netv2
S=$(mktemp -d /tmp/porygon-resume-loadtime.XXXXXX)
echo "$S" > "$D/SCRATCH"; echo WAITING > "$D/STATUS"
trap 'rc=$?; rm -rf "$S"; if ((rc)); then echo "FAILED exit $rc" > "$D/STATUS"; fi' EXIT
trap 'exit 124' TERM
until grep -qE '^(COMPLETE|FAILED)' "$(dirname "$D")/bf16/STATUS"; do sleep 60; done
echo RUNNING > "$D/STATUS"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$N/bin/py-src-24c633f" - "$N/runs/r1/20261214-112815-1581594/G9q/pool" "$S" > "$D/RESULT.json.tmp" <<'PY'
import json, shutil, statistics, sys, time
from pathlib import Path
import torch
from porygon.v2 import model
pool, tmp = Path(sys.argv[1]), Path(sys.argv[2])
old = sorted(pool.glob("*.pt"))[:-128]
picks = [old[round(i * (len(old) - 1) / 63)] for i in range(64)]
def timed(path):
    start = time.perf_counter(); net = model.load(path); return time.perf_counter() - start, net
rows = []
for i, src in enumerate(picks):
    a, b = tmp / "original.pt", tmp / "compact.pt"
    shutil.copyfile(src, a)
    start = time.perf_counter()
    ck = torch.load(a, map_location="cpu", weights_only=True)
    names = {k for k, v in model.load(a).named_parameters() if v.dtype == torch.float32}
    torch.save({**ck, "state_dict": {k: v.half() if k in names else v for k, v in ck["state_dict"].items()}}, b)
    pack = time.perf_counter() - start
    if i == 0:
        timed(a), timed(b)
    order = (a, b) if i % 2 else (b, a)
    got = {p: timed(p) for p in order}
    x, y = got[a][1], got[b][1]
    assert all(p.dtype == torch.float32 for p in y.parameters())
    assert all(torch.equal(p, y.get_buffer(k)) for k, p in x.named_buffers())
    assert all(torch.equal(p.half().float() if k in names else p, y.get_parameter(k)) for k, p in x.named_parameters())
    rows.append({"snapshot": src.name, "original_s": got[a][0], "compact_s": got[b][0], "pack_s": pack,
                 "original_bytes": a.stat().st_size, "compact_bytes": b.stat().st_size})
med = {k: statistics.median(r[k] for r in rows) for k in ("original_s", "compact_s", "pack_s")}
print(json.dumps({"loader": model.__file__, "pool": len(old) + 128, "median": med,
                  "median_paired_ratio": statistics.median(r["compact_s"] / r["original_s"] for r in rows),
                  "pass": med["compact_s"] <= 1.1 * med["original_s"], "rows": rows}, indent=1))
PY
mv "$D/RESULT.json.tmp" "$D/RESULT.json"; date -u +%FT%TZ > "$D/FINISHED"; echo COMPLETE > "$D/STATUS"
