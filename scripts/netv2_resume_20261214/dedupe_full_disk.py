"""Replace byte-identical checkpoint copies in finished runs by hard links on a disk that is full nearly all the time.

    python dedupe_full_disk.py hash INVENTORY.tsv ROOT READY.tsv --live PREFIX ... --keep PREFIX ... [--jobs N]
    python dedupe_full_disk.py link READY.tsv ROOT MANIFEST.tsv [--wait S] [--rounds N]

The rules are those of dedupe_mirrors.py (same name, size and time; both files read in full with the same SHA-256; live runs left alone; the
copy's name is replaced atomically by a link to the kept file, so every path stays readable at every moment). What is new: `hash` compares
everything beforehand and writes the pairs with what identifies both files (inode, size, time, owner); `link` only looks whether both
are still exactly those files and then links. The disk takes new names only for moments, so nothing slow may stand between two links. Both the
new name and the rename may be refused: they are tried again until they pass. READY.tsv rows: SHA-256, copy, its identity, reference, its identity.
"""
import argparse
import collections
import concurrent.futures
import errno
import hashlib
import os
import time
from pathlib import Path

FULL = (errno.EDQUOT, errno.ENOSPC)
SUFFIX = ".dedupe-link"


def identity(path):
    s = os.stat(path, follow_symlinks=False)  # no device number: it differs between machines
    return ":".join(map(str, (s.st_ino, s.st_size, s.st_mtime_ns, s.st_uid, s.st_gid)))


def digest(path):
    with open(path, "rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return value


def group(task):
    """One set of same name, size and time: the pairs whose contents are equal."""
    root, keep, paths = task
    seen, out, reference = {}, [], None
    for rel in paths:
        try:
            now = identity(root / rel)
            if reference is None:
                reference = rel, now
                continue
            if now == reference[1] or rel.startswith(keep) or now.split(":")[1:] != reference[1].split(":")[1:]:
                continue
            for r, i in ((reference[0], reference[1]), (rel, now)):
                if i not in seen:
                    seen[i] = digest(root / r)
                    if identity(root / r) != i:
                        raise OSError(f"{r} changed while it was read")
        except OSError as e:
            print("left out:", rel, e, flush=True)
            continue
        if seen[now] == seen[reference[1]]:
            out.append("\t".join((seen[now], rel, now, *reference)))
        else:
            print("content differs, kept:", rel, flush=True)
    return out


def hash_all(args):
    groups, links = collections.defaultdict(list), {}
    for line in args.inventory.read_text().splitlines():
        _, n, size, mtime, path = line.split("\t")
        if path.endswith(".pt") and int(size) > 1_000_000 and not path.startswith(tuple(args.live)):
            groups[(os.path.basename(path), int(size), mtime)].append(path)
            links[path] = int(n)
    keep = tuple(args.keep)
    tasks = [(args.root, keep, sorted(paths, key=lambda p: (not p.startswith(keep), -links[p], p))) for paths in groups.values() if len(paths) > 1]
    pairs = 0
    tmp = args.ready.with_suffix(".tmp")
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool, open(tmp, "w") as out:
        for k, rows in enumerate(pool.map(group, tasks), 1):
            pairs += len(rows)
            out.writelines(row + "\n" for row in rows)
            if k % 200 == 0:
                print(f"{k} of {len(tasks)} sets, {pairs} pairs", flush=True)
    os.replace(tmp, args.ready)
    print(f"HASHED {len(tasks)} sets, {pairs} pairs", flush=True)


def patient(act, wait, stop):
    while True:
        try:
            return act()
        except OSError as e:
            if e.errno not in FULL:
                raise
            if stop():
                raise
            time.sleep(wait)


def link_all(args):
    done = freed = skipped = 0
    tries = [args.rounds]

    def stop():
        if tries[0] is None:
            return False
        tries[0] -= 1
        return tries[0] < 0

    with open(args.manifest, "a", buffering=1) as manifest:
        for line in args.ready.read_text().splitlines():
            sha, rel, was, ref, ref_was = line.split("\t")
            path, reference = args.root / rel, args.root / ref
            temporary = path.with_name(path.name + SUFFIX)
            try:
                if identity(path) == ref_was:  # linked already
                    temporary.unlink(missing_ok=True)
                    continue
                if identity(path) != was or identity(reference) != ref_was:
                    raise ValueError("no longer the file that was compared")
                if os.path.lexists(temporary) and identity(temporary) != ref_was:
                    temporary.unlink()
                if not os.path.lexists(temporary):
                    patient(lambda: os.link(reference, temporary), args.wait, stop)
                if identity(temporary) != ref_was or identity(path) != was:  # looked at again: the wait may have been long
                    raise ValueError("changed while waiting for room")
                last = os.stat(path).st_nlink == 1

                def swap():
                    if identity(path) != was:
                        raise ValueError("changed while waiting for room")
                    os.replace(temporary, path)

                patient(swap, args.wait, stop)
                if identity(path) != ref_was:
                    raise RuntimeError(f"replacement not confirmed: {rel}")
            except (ValueError, FileNotFoundError) as e:
                temporary.unlink(missing_ok=True)
                print("kept:", rel, e, flush=True)
                skipped += 1
                continue
            size = int(was.split(":")[1])
            manifest.write(f"{sha}\t{size}\t{size if last else 0}\t{rel}\t{ref}\n")
            done += 1
            freed += size if last else 0
            if done % 200 == 0:
                print(f"{time.strftime('%FT%TZ', time.gmtime())} linked {done}, freed {freed / 1e9:.1f} GB, skipped {skipped}", flush=True)
    print(f"DONE linked {done}, freed {freed / 1e9:.1f} GB, skipped {skipped}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(required=True)
    a = sub.add_parser("hash")
    a.add_argument("inventory", type=Path)
    a.add_argument("root", type=Path)
    a.add_argument("ready", type=Path)
    a.add_argument("--live", action="append", required=True)
    a.add_argument("--keep", action="append", required=True)
    a.add_argument("--jobs", type=int, default=4)
    a.set_defaults(run=hash_all)
    b = sub.add_parser("link")
    b.add_argument("ready", type=Path)
    b.add_argument("root", type=Path)
    b.add_argument("manifest", type=Path)
    b.add_argument("--wait", type=float, default=.1)
    b.add_argument("--rounds", type=int, help="give up after so many refusals (tests)")
    b.set_defaults(run=link_all)
    args = cli.parse_args()
    args.run(args)
