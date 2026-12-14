import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import zlib

import numpy as np

root = Path(sys.argv[1])
roster = Path(sys.argv[2]).read_text().splitlines()
assert len(roster) == 12 and len(set(roster)) == 12
records = []
for i in range(0, len(roster), 4):
    names = roster[i:i + 4]
    anchor = (root / names[0]).read_bytes()
    anchors = np.frombuffer(anchor, dtype=np.uint8)
    stored_independent = len(zlib.compress(anchor, 1))
    stored_delta = stored_independent
    raw_bytes = len(anchor)
    for name in names[1:]:
        target = (root / name).read_bytes()
        assert len(target) == len(anchor)
        raw_bytes += len(target)
        raw = np.frombuffer(target, dtype=np.uint8)
        separate = zlib.compress(target, 1)
        xor = np.bitwise_xor(anchors, raw).tobytes()
        delta = zlib.compress(xor, 1)
        decode = []
        for _ in range(3):
            start = time.perf_counter()
            recovered = np.bitwise_xor(anchors, np.frombuffer(zlib.decompress(delta), dtype=np.uint8)).tobytes()
            decode.append(time.perf_counter() - start)
        assert target == recovered
        stored_independent += len(separate)
        stored_delta += len(delta)
        records.append({"anchor": names[0], "target": name, "sha256": hashlib.sha256(target).hexdigest(),
                        "bytes": len(target), "independent_zlib_ratio": len(separate)/len(target),
                        "delta_zlib_ratio": len(delta)/len(target), "median_decode_seconds": statistics.median(decode)})
    records.append({"group": names, "independent_archive_ratio": stored_independent / raw_bytes,
                    "delta_archive_ratio": stored_delta / raw_bytes})
print(json.dumps({"method": "zlib level 1, regular zip checkpoints, bytewise XOR against group anchor", "records": records},
                 indent=2))
