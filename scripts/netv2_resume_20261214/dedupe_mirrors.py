"""Replace byte-identical checkpoint copies in finished run mirrors by hard links. No path and no content is lost.

    python dedupe_mirrors.py INVENTORY.tsv ROOT MANIFEST.tsv --live PREFIX ... --keep PREFIX ... [--limit N] [--shard I N]

INVENTORY.tsv rows: inode, links, size, mtime, path relative to ROOT (find -printf '%i\\t%n\\t%s\\t%T@\\t%p\\n').
Candidates share file name, size and modification time. Both files are read in full and must have the same SHA-256
before the copy's directory entry is atomically replaced by a link to the reference. Both files are checked again
after hashing, immediately before the replacement. Files under a --live prefix (running jobs) are ignored. Files under
a --keep prefix are never replaced and are preferred as references, then the copy with the most links. MANIFEST.tsv lists completed replacements:
SHA-256, size, bytes released, replaced path, reference path.
"""
import argparse
import collections
import errno
import hashlib
import os
import time
from pathlib import Path


def identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def digest(path):
    with open(path, "rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)  # leave the host's page cache to its job
        return value


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--live", action="append", required=True)
    cli.add_argument("--keep", action="append", required=True)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"), help="file names this run owns")
    args = cli.parse_args()
    groups, count = collections.defaultdict(list), {}
    for line in args.inventory.read_text().splitlines():
        _, links, size, mtime, path = line.split("\t")
        name = os.path.basename(path)
        if int(hashlib.md5(name.encode()).hexdigest(), 16) % args.shard[1] != args.shard[0]:
            continue
        if path.endswith(".pt") and int(size) > 1_000_000 and not path.startswith(tuple(args.live)):
            groups[(name, int(size), mtime)].append(path)
            count[path] = int(links)
    keep = tuple(args.keep)
    done = freed = skipped = 0
    with open(args.manifest, "a", buffering=1) as manifest:
        for _, paths in sorted(groups.items(), key=lambda item: (-len(item[1]) * item[0][1], item[0])):
            paths.sort(key=lambda path: (not path.startswith(keep), -count[path], path))  # the copy that most names share stays
            reference = None
            for rel in paths:
                path = args.root / rel
                try:
                    now = path.stat()
                except FileNotFoundError:
                    continue
                if reference is None:
                    reference, ref_stat, ref_digest = path, now, None
                    continue
                if (now.st_dev, now.st_ino) == (ref_stat.st_dev, ref_stat.st_ino) or rel.startswith(keep):
                    continue
                if (now.st_size, now.st_mtime_ns, now.st_uid, now.st_gid) != (
                        ref_stat.st_size, ref_stat.st_mtime_ns, ref_stat.st_uid, ref_stat.st_gid):
                    skipped += 1
                    continue
                ref_digest = ref_digest or digest(reference)
                if not os.access(path.parent, os.W_OK):
                    skipped += 1
                    continue
                if digest(path) != ref_digest:
                    print("content differs, kept:", rel, flush=True)
                    skipped += 1
                    continue
                temporary = path.with_name(path.name + ".dedupe-link")
                temporary.unlink(missing_ok=True)
                while True:
                    try:
                        os.link(reference, temporary)
                        break
                    except OSError as e:  # the shared disk has no room even for a name: wait, the files are checked again below
                        if e.errno not in (errno.EDQUOT, errno.ENOSPC):
                            raise
                        time.sleep(20)
                if identity(temporary.stat()) != identity(ref_stat) or identity(path.stat()) != identity(now):
                    temporary.unlink()
                    print("changed while hashing, kept:", rel, flush=True)
                    skipped += 1
                    continue
                os.replace(temporary, path)
                if path.stat().st_ino != ref_stat.st_ino:
                    raise RuntimeError(f"replacement not confirmed: {rel}")
                released = now.st_size if now.st_nlink == 1 else 0
                manifest.write(f"{ref_digest}\t{now.st_size}\t{released}\t{rel}\t{reference.relative_to(args.root)}\n")
                done += 1
                freed += released
                if done % 500 == 0:
                    print(f"linked {done}, freed {freed / 1e9:.1f} GB, skipped {skipped}", flush=True)
                if args.limit and done >= args.limit:
                    print(f"LIMIT linked {done}, freed {freed / 1e9:.1f} GB, skipped {skipped}", flush=True)
                    return
    print(f"DONE linked {done}, freed {freed / 1e9:.1f} GB, skipped {skipped}", flush=True)


if __name__ == "__main__":
    main()
