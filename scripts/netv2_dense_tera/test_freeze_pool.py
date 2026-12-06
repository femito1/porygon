"""Tests for freeze_pool.py."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_pool import FreezeError, freeze, main


def test_source_change_during_copy_is_rejected(tmp_path, monkeypatch):
    import freeze_pool
    src = tmp_path / "source"
    src.mkdir()
    info = _make_file(src / "one.pt", b"original")
    cat = _write_catalog(tmp_path / "catalog.json", src, [dict(path="one.pt",
        size_bytes=info["size_bytes"], mtime_ns=info["mtime_ns"], eligible_at_parent_step=True)])
    original = freeze_pool._check_source_stat
    checks = []
    def changing(path, size, mtime):
        checks.append(path)
        if len(checks) == 2:
            path.write_bytes(b"changed after reading")
        original(path, size, mtime)
    monkeypatch.setattr(freeze_pool, "_check_source_stat", changing)
    out = tmp_path / "output"
    with pytest.raises(FreezeError, match="source changed"):
        freeze(cat, out)
    assert len(checks) == 2 and (out / "FAILED").exists()
    assert not (out / "COMPLETE").exists()


def _make_file(path: Path, data: bytes) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    st = os.lstat(path)
    return {
        "size_bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _write_catalog(
    catalog_path: Path,
    source_dir: Path,
    records: list[dict[str, object]],
    parent_steps: int = 12345,
) -> Path:
    payload = {
        "status": "METADATA-CATALOG-ONLY-NOT-A-FROZEN-POOL",
        "captured_utc": "2026-12-06T13:04:09+00:00",
        "source": str(source_dir),
        "parent_steps": parent_steps,
        "records": records,
    }
    catalog_path.write_text(json.dumps(payload), encoding="utf-8")
    return catalog_path


def test_freeze_success_exact_files_hash_readonly_and_ineligible_omitted(tmp_path: Path) -> None:
    src = tmp_path / "src_pool"
    src.mkdir()
    m1 = _make_file(src / "001.pt", b"checkpoint-one")
    m2 = _make_file(src / "sub" / "002.pt", b"checkpoint-two")
    m3 = _make_file(src / "003.pt", b"ineligible-checkpoint")
    src_mode_before = stat.S_IMODE(os.lstat(src / "001.pt").st_mode)

    cat = _write_catalog(
        tmp_path / "catalog.json",
        src,
        [
            {"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": True},
            {"path": "sub/002.pt", "size_bytes": m2["size_bytes"], "mtime_ns": m2["mtime_ns"], "eligible_at_parent_step": True},
            {"path": "003.pt", "size_bytes": m3["size_bytes"], "mtime_ns": m3["mtime_ns"], "eligible_at_parent_step": False},
        ],
    )
    out = tmp_path / "frozen"
    manifest = freeze(cat, out)

    assert (out / "COMPLETE").is_file()
    assert not (out / "FAILED").exists()
    assert (out / "001.pt").read_bytes() == b"checkpoint-one"
    assert (out / "sub" / "002.pt").read_bytes() == b"checkpoint-two"
    assert not (out / "003.pt").exists()

    # Read-only destination, untouched source (no hardlink, no chmod).
    assert stat.S_IMODE(os.lstat(out / "001.pt").st_mode) == 0o444
    assert stat.S_IMODE(os.lstat(out / "sub" / "002.pt").st_mode) == 0o444
    assert stat.S_IMODE(os.lstat(src / "001.pt").st_mode) == src_mode_before
    assert os.lstat(out / "001.pt").st_ino != os.lstat(src / "001.pt").st_ino

    loaded = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert loaded == manifest
    assert loaded["file_count"] == 2
    assert loaded["parent_steps"] == 12345
    assert [f["path"] for f in loaded["files"]] == ["001.pt", "sub/002.pt"]
    assert loaded["files"][0]["sha256"] == m1["sha256"]
    assert loaded["files"][1]["sha256"] == m2["sha256"]


def test_missing_or_changed_source_fails_without_complete_and_preserves_partial(tmp_path: Path) -> None:
    src = tmp_path / "src_pool"
    src.mkdir()
    m1 = _make_file(src / "001.pt", b"ok-file")
    m2 = _make_file(src / "002.pt", b"will-change")

    cat = _write_catalog(
        tmp_path / "catalog.json",
        src,
        [
            {"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": True},
            {"path": "002.pt", "size_bytes": m2["size_bytes"], "mtime_ns": m2["mtime_ns"], "eligible_at_parent_step": True},
        ],
    )

    # Mutate 002.pt after catalog capture.
    (src / "002.pt").write_bytes(b"changed-content!!")
    out_changed = tmp_path / "out_changed"
    with pytest.raises(FreezeError, match="source changed"):
        freeze(cat, out_changed)
    assert (out_changed / "FAILED").is_file()
    assert not (out_changed / "COMPLETE").exists()
    assert (out_changed / "001.pt").read_bytes() == b"ok-file"

    # Missing 002.pt.
    (src / "002.pt").unlink()
    out_missing = tmp_path / "out_missing"
    with pytest.raises(FreezeError, match="missing source"):
        freeze(cat, out_missing)
    assert (out_missing / "FAILED").is_file()
    assert not (out_missing / "COMPLETE").exists()
    assert (out_missing / "001.pt").is_file()


@pytest.mark.parametrize("bad_path", ["../escape.pt", "a/../../b.pt", "/abs/path.pt", "a\\b.pt"])
def test_traversal_and_absolute_paths_rejected(tmp_path: Path, bad_path: str) -> None:
    src = tmp_path / "src_pool"
    src.mkdir()
    cat = _write_catalog(
        tmp_path / "catalog.json",
        src,
        [{"path": bad_path, "size_bytes": 1, "mtime_ns": 1, "eligible_at_parent_step": True}],
    )
    out = tmp_path / "out"
    with pytest.raises(FreezeError):
        freeze(cat, out)
    assert (out / "FAILED").is_file()
    assert not (out / "COMPLETE").exists()


def test_duplicate_symlink_and_empty_eligible_rejected(tmp_path: Path) -> None:
    src = tmp_path / "src_pool"
    src.mkdir()
    m1 = _make_file(src / "001.pt", b"abc")

    # Duplicate path.
    cat_dup = _write_catalog(
        tmp_path / "cat_dup.json",
        src,
        [
            {"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": True},
            {"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": True},
        ],
    )
    with pytest.raises(FreezeError, match="duplicate"):
        freeze(cat_dup, tmp_path / "out_dup")

    # Symlink source.
    link = src / "link.pt"
    link.symlink_to(src / "001.pt")
    st_link = os.lstat(link)
    cat_link = _write_catalog(
        tmp_path / "cat_link.json",
        src,
        [{"path": "link.pt", "size_bytes": st_link.st_size, "mtime_ns": st_link.st_mtime_ns, "eligible_at_parent_step": True}],
    )
    with pytest.raises(FreezeError, match="symlink"):
        freeze(cat_link, tmp_path / "out_link")

    # Empty eligible set.
    cat_empty = _write_catalog(
        tmp_path / "cat_empty.json",
        src,
        [{"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": False}],
    )
    with pytest.raises(FreezeError, match="empty eligible"):
        freeze(cat_empty, tmp_path / "out_empty")


def test_existing_destination_rejected(tmp_path: Path) -> None:
    src = tmp_path / "src_pool"
    src.mkdir()
    m1 = _make_file(src / "001.pt", b"abc")
    cat = _write_catalog(
        tmp_path / "catalog.json",
        src,
        [{"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": True}],
    )
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("untouched", encoding="utf-8")

    with pytest.raises(FreezeError, match="already exists"):
        freeze(cat, out)
    assert marker.read_text(encoding="utf-8") == "untouched"
    assert not (out / "FAILED").exists()
    assert not (out / "COMPLETE").exists()


def test_cli_requires_slurm_job_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src_pool"
    src.mkdir()
    m1 = _make_file(src / "001.pt", b"cli-data")
    cat = _write_catalog(
        tmp_path / "catalog.json",
        src,
        [{"path": "001.pt", "size_bytes": m1["size_bytes"], "mtime_ns": m1["mtime_ns"], "eligible_at_parent_step": True}],
    )
    out = tmp_path / "cli_out"

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert main(["--catalog", str(cat), "--out", str(out)]) == 2
    assert not out.exists()

    monkeypatch.setenv("SLURM_JOB_ID", "999999")
    assert main(["--catalog", str(cat), "--out", str(out)]) == 0
    assert (out / "COMPLETE").is_file()
