import hashlib
import json
from pathlib import Path
import shutil
import statistics
import tempfile
import time

root = Path("/vol/bitbucket/fr1226/porygon-ws-netv2/runs/r1/20261214-112815-1581594/G9q/pool")
files = sorted(root.glob("*.pt"), key=lambda path: (path.stat().st_mtime_ns, path.name))
count = len(files)
assert count > 128
indices = [(i + 1) * (count - 1) // 9 for i in range(8)]

def hash_file(path):
    start = time.perf_counter()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, time.perf_counter() - start

rows = []
with tempfile.TemporaryDirectory(prefix="porygon-tier-test.", dir="/tmp") as scratch:
    for index in indices:
        remote = files[index]
        local = Path(scratch) / remote.name
        sha, cold = hash_file(remote)
        second_sha, warm = hash_file(remote)
        shutil.copy2(remote, local)
        local_sha, local_time = hash_file(local)
        assert sha == second_sha == local_sha and remote.stat().st_mtime_ns == local.stat().st_mtime_ns
        rows.append({"id": remote.name, "file_bytes": remote.stat().st_size, "sha256": sha,
                     "first_nfs_seconds": cold, "repeat_nfs_seconds": warm, "tmpfs_seconds": local_time})
        local.unlink()
print(json.dumps({"pool_entries": count, "measurements": rows,
                  "median_seconds": {key: statistics.median(r[key] for r in rows)
                                     for key in ("first_nfs_seconds", "repeat_nfs_seconds", "tmpfs_seconds")}},
                 indent=2))
