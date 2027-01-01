"""keep_pool.py POOL RUNS LINEAGE DEST [--after STEPS] [--cap BYTES] [--every S] [--once] : beside a job of the main line. A new opponent
that the shared disk has not taken yet (no RUNS/*/LINEAGE/pool holds the same network under its name) is written to DEST on the home disk in half precision
(scripts/compact_snapshot_pool.py: read back and compared), with its time. The next job takes its opponents from there too
(netv2.env v31). Nothing is ever removed; when the room gets short (80%, 90% of --cap) only one opponent per 4M, 9M decisions is added, and the others follow when poolmove.sh has made room. On 2026-12-28 the full shared disk refused the run's folder for hours, and the opponents of
those hours lay only in the machine's memory.
"""
import argparse
import fcntl
import os
import shutil
import time
from pathlib import Path

import torch
from compact_snapshot_pool import compact

from porygon.v2.model import load

SOUND = {}  # file on the shared disk -> (its size and time when it was compared, whether it is the same network)


def there(runs, lineage):
    """Name -> files that the run's folders on the shared disk hold; None if none can be read (then nothing is decided)."""
    names, read = {}, 0
    for folder in sorted(runs.glob("[0-9]*"))[-8:]:
        try:
            for name in os.listdir(folder / lineage / "pool"):
                names.setdefault(name, []).append(folder / lineage / "pool" / name)
            read += 1
        except OSError:
            pass
    return names if read else None


def sound(path, mine):
    """Whether the shared disk's file is the network in `mine` (either may be in half precision). A name alone proves nothing: a full disk can leave a broken file."""
    try:
        now = path.stat()
        now = (now.st_size, now.st_mtime_ns)
        if SOUND.get(path, (None,))[0] != now:
            a, b = load(path).state_dict(), load(mine).state_dict()
            SOUND[path] = now, a.keys() == b.keys() and all(torch.equal(a[k].half(), b[k].half()) if a[k].is_floating_point() else torch.equal(a[k], b[k]) for k in a)
        return SOUND[path][1]
    except Exception:  # cut off, or cannot be read now
        return False


def once(pool, runs, lineage, dest, after, cap, spread=1):
    said, taken = [], there(runs, lineage)
    if taken is None:
        return ["no folder of the run can be read"]
    # A copy that poolmove.sh has turned into a link to the shared disk takes no room here; a link whose file is gone counts as missing.
    have = {p.name: 0 if p.is_symlink() else p.stat().st_size for p in dest.glob("*.pt") if p.exists()}
    last = after
    for path in sorted(pool.glob("*.pt")):
        if not path.stem.isdigit() or int(path.stem) <= after:
            continue
        if path.name in have or any(sound(p, path) for p in taken.get(path.name, ())):
            last = int(path.stem)
            continue
        full = sum(have.values()) / cap
        if int(path.stem) - last < (9e6 if full > .9 else 4e6 if full > .8 else 0) * spread:
            continue
        if path.name in taken:
            said.append(f"NOT whole on the shared disk: {path.name}")
        tmp, before = dest / (path.name + ".tmp"), path.stat()
        if sum(have.values()) + before.st_size > cap:
            return said + [f"full at {sum(have.values()) / 1e9:.2f} GB: {path.name} not kept"]
        try:
            if not compact(path, tmp):
                shutil.copyfile(path, tmp)
            os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(tmp, dest / path.name)
            have[path.name], last = (dest / path.name).stat().st_size, int(path.stem)
            said.append(f"kept {path.name}")
        except Exception as e:  # no room, or the file is still being written: the next round tries again
            said.append(f"NOT kept {path.name}: {type(e).__name__} {e}"[:200])
        finally:
            tmp.unlink(missing_ok=True)
    return said


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("pool", type=Path)
    cli.add_argument("runs", type=Path)
    cli.add_argument("lineage")
    cli.add_argument("dest", type=Path)
    cli.add_argument("--after", type=int, default=6_780_020_423)  # the last one from before the main line saw its own Tera types
    cli.add_argument("--cap", type=float, default=2.5e9)
    cli.add_argument("--spread", type=float, default=1, help="unit of the distances when the room gets short (tests)")
    cli.add_argument("--every", type=float, default=600)
    cli.add_argument("--once", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.dest.mkdir(parents=True, exist_ok=True)
    lock = open(args.pool.parents[2] / ".keep-pool.lock", "w")  # LOCAL: not mirrored
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("already runs")
    last = None
    while args.pool.is_dir():
        for line in (said := once(args.pool, args.runs, args.lineage, args.dest, args.after, args.cap, args.spread)):
            if line != last:
                print(time.strftime("%FT%TZ", time.gmtime()), line, flush=True)
            last = line
        if args.once:
            break
        time.sleep(args.every)
