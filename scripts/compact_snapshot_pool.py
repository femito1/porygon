"""Rewrite old opponent snapshots in a live pool with FP16 weights, to free node memory.

    python scripts/compact_snapshot_pool.py POOL --originals DIR [--keep 128] [--limit N] [--dry-run]

Only top-level POOL/*.pt files older than the newest --keep are touched (pool/frozen never is). A file is replaced
only if DIR holds a copy with the same size and modification time. Each compact file is written as NAME.pt.tmp,
reloaded with the trainer's loader and compared with the rounded original, given the original's modification time
(the pool sampler orders snapshots by it) and swapped in atomically. Already compact files are skipped, so a second
run is safe. Loading restores float32 weights.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from porygon.v2.model import load


def compact(src, tmp):
    """Write the FP16 form of `src` to `tmp` and verify it; False if `src` is already compact."""
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    original = load(src)
    names = [name for name, _ in original.named_parameters()]
    if all(state[name].dtype == torch.float16 for name in names):
        return False
    assert all(state[name].dtype == torch.float32 for name in names), src
    small = {**state, **{name: state[name].half() for name in names}}
    assert all(torch.isfinite(small[name]).all() for name in names), src
    with open(tmp, "wb") as stream:
        torch.save({**checkpoint, "state_dict": small}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    restored = load(tmp)
    assert restored.gen == original.gen and restored.cfg == original.cfg
    for name, value in restored.named_parameters():
        assert value.dtype == torch.float32 and torch.equal(value, state[name].half().float()), (src, name)
    for name, value in original.named_buffers():
        assert torch.equal(restored.get_buffer(name), value), (src, name)
    return True


def run(pool, originals, keep, limit=None, dry_run=False):
    files = sorted(pool.glob("*.pt"), key=lambda path: path.stat().st_mtime)
    old = files[:-keep] if keep else files
    done = {"pool": len(files), "eligible": len(old), "compacted": 0, "already": 0, "no_original": 0, "freed": 0}
    for path in old:
        if limit is not None and done["compacted"] >= limit:
            break
        before = path.stat()
        backup = originals / path.name
        kept = backup.stat() if backup.exists() else None
        tmp = path.with_name(path.name + ".tmp")
        if kept is None or (kept.st_size, int(kept.st_mtime)) != (before.st_size, int(before.st_mtime)):
            # an earlier run's output: the original's modification time, and smaller
            small = (kept is not None and before.st_size < kept.st_size
                     and int(before.st_mtime) == int(kept.st_mtime))
            done["already" if small else "no_original"] += 1
            continue
        if dry_run:
            done["compacted"] += 1
            continue
        try:
            if not compact(path, tmp):
                done["already"] += 1
                continue
            os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
            size = tmp.stat().st_size
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        done["compacted"] += 1
        done["freed"] += before.st_size - size
        if done["compacted"] % 100 == 0:
            print(json.dumps(done), flush=True)
    return done


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("pool", type=Path)
    cli.add_argument("--originals", type=Path, required=True)
    cli.add_argument("--keep", type=int, default=128)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    if args.keep < 4 or args.pool.resolve() == args.originals.resolve():
        cli.error("keep at least the four most recent snapshots, and store the originals elsewhere")
    torch.set_num_threads(1)
    print(json.dumps(run(args.pool, args.originals, args.keep, args.limit, args.dry_run)))
