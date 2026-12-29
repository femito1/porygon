"""scripts/netv2_resume_20261214/dedupe_full_disk.py: only equal copies in finished runs become links, every path stays readable, and a disk that refuses names or renames only makes it wait."""
import argparse
import errno
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts/netv2_resume_20261214"))
import dedupe_full_disk as d  # noqa: E402

BIG = 1_000_001


def make(root, files):
    rows = []
    for rel, fill in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fill * BIG)
        os.utime(p, (1000, 1000))
    for rel in files:
        s = (root / rel).stat()
        rows.append(f"{s.st_ino}\t{s.st_nlink}\t{s.st_size}\t1000.0\t{rel}")
    (root / "inv.tsv").write_text("\n".join(rows) + "\n")


def hashed(root):
    d.hash_all(argparse.Namespace(inventory=root / "inv.tsv", root=root, ready=root / "ready.tsv", live=["runs/live"], keep=["runs/keep"], jobs=2))
    return [line.split("\t") for line in (root / "ready.tsv").read_text().splitlines()]


def link(root, **more):
    d.link_all(argparse.Namespace(**{"ready": root / "ready.tsv", "root": root, "manifest": root / "man.tsv", "wait": 0, "rounds": None, **more}))


FILES = {"runs/a/x.pt": b"1", "runs/b/x.pt": b"1", "runs/c/x.pt": b"2", "runs/live/x.pt": b"1", "runs/keep/x.pt": b"1", "runs/a/y.pt": b"3", "runs/b/y.pt": b"3"}


def content(root):
    return {rel: (root / rel).read_bytes()[:1] for rel in FILES}


def test_only_equal_copies_in_finished_runs(tmp_path):
    make(tmp_path, FILES)
    assert sorted((r[1], r[3]) for r in hashed(tmp_path)) == [("runs/a/x.pt", "runs/keep/x.pt"), ("runs/b/x.pt", "runs/keep/x.pt"), ("runs/b/y.pt", "runs/a/y.pt")]
    link(tmp_path)
    assert content(tmp_path) == FILES
    ino = {rel: (tmp_path / rel).stat().st_ino for rel in FILES}
    assert ino["runs/a/x.pt"] == ino["runs/b/x.pt"] == ino["runs/keep/x.pt"] and ino["runs/a/y.pt"] == ino["runs/b/y.pt"]
    assert len({ino["runs/keep/x.pt"], ino["runs/c/x.pt"], ino["runs/live/x.pt"]}) == 3
    link(tmp_path)  # a second run finds nothing to do
    assert len((tmp_path / "man.tsv").read_text().splitlines()) == 3 and not list(tmp_path.rglob("*.dedupe-link"))


@pytest.mark.parametrize("name", ["link", "replace"])
def test_a_full_disk_makes_it_wait(tmp_path, monkeypatch, name):
    make(tmp_path, FILES)
    hashed(tmp_path)
    real, calls = getattr(os, name), []

    def refuse(*a):
        calls.append(a)
        assert content(tmp_path) == FILES
        if len(calls) % 4:
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        return real(*a)

    monkeypatch.setattr(os, name, refuse)
    link(tmp_path)
    assert len(calls) == 12 and len((tmp_path / "man.tsv").read_text().splitlines()) == 3 and content(tmp_path) == FILES


def test_stopped_between_name_and_rename_goes_on(tmp_path, monkeypatch):
    make(tmp_path, FILES)
    hashed(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError(errno.EDQUOT, "full")))
        with pytest.raises(OSError):
            link(tmp_path, rounds=2)
    assert list(tmp_path.rglob("*.dedupe-link")) and content(tmp_path) == FILES
    link(tmp_path)
    assert not list(tmp_path.rglob("*.dedupe-link")) and content(tmp_path) == FILES


def test_a_file_that_changed_since_is_kept(tmp_path):
    make(tmp_path, FILES)
    hashed(tmp_path)
    (tmp_path / "runs/b/y.pt").write_bytes(b"9" * BIG)
    link(tmp_path)
    assert (tmp_path / "runs/b/y.pt").read_bytes()[:1] == b"9" and (tmp_path / "runs/a/x.pt").stat().st_nlink == 3
