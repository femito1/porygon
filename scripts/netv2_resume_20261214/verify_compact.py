"""Read-only: every compact snapshot must equal the FP16 rounding of its full-size original, buffers and metadata included."""
import json
import os
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)
originals, compact = Path(sys.argv[1]), Path(sys.argv[2])
n = same = full = 0
bad = []
for a in sorted(originals.glob("*.pt")):
    b = compact / a.name
    n += 1
    if a.stat().st_ino == b.stat().st_ino:
        full += 1
        continue
    x, y = (torch.load(p, map_location="cpu", weights_only=True) for p in (a, b))
    s, t = x.pop("state_dict"), y.pop("state_dict")
    ok = str(x) == str(y) and list(s) == list(t) and a.stat().st_mtime_ns == b.stat().st_mtime_ns
    ok = ok and all(s[k].dtype != torch.float16 for k in s)
    ok = ok and all(torch.equal(t[k], s[k].half() if t[k].dtype == torch.float16 else s[k]) for k in s)
    if ok:
        same += 1
    else:
        bad.append(a.name)
    for p in (a, b):
        with open(p, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if n % 50 == 0:
        print(n, same, full, bad[:5], file=sys.stderr, flush=True)
print(json.dumps({"originals": n, "compact_matches_original": same, "full_size_same_file": full, "bad": bad}))
