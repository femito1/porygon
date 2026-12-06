"""Bounded mechanical archive helper for freezing eligible pool checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

CHUNK_SIZE = 1024 * 1024
RESERVED_NAMES = frozenset({"manifest.json", "COMPLETE", "FAILED"})


class FreezeError(RuntimeError):
    """Fail-closed error raised during pool freezing."""


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_rel_path(rel_str: Any) -> str:
    if not isinstance(rel_str, str) or not rel_str:
        raise FreezeError(f"invalid record path: {rel_str!r}")
    if os.path.isabs(rel_str) or rel_str.startswith(("/", "\\")) or "\\" in rel_str:
        raise FreezeError(f"absolute or backslash path rejected: {rel_str!r}")
    parts = PurePosixPath(rel_str).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise FreezeError(f"traversal or invalid segment rejected: {rel_str!r}")
    norm = PurePosixPath(*parts).as_posix()
    if norm in RESERVED_NAMES:
        raise FreezeError(f"reserved output name rejected: {rel_str!r}")
    return norm


def _check_source_stat(src: Path, expected_size: int, expected_mtime_ns: int) -> None:
    try:
        st = os.lstat(src)
    except FileNotFoundError as exc:
        raise FreezeError(f"missing source file: {src}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise FreezeError(f"symlink source rejected: {src}")
    if not stat.S_ISREG(st.st_mode):
        raise FreezeError(f"non-regular source file rejected: {src}")
    if st.st_size != expected_size or st.st_mtime_ns != expected_mtime_ns:
        raise FreezeError(f"source changed for {src}: expected ({expected_size}, {expected_mtime_ns}), got ({st.st_size}, {st.st_mtime_ns})")


def _copy_verified(src: Path, dst: Path, expected_size: int, expected_mtime_ns: int) -> str:
    _check_source_stat(src, expected_size, expected_mtime_ns)
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest, copied = hashlib.sha256(), 0
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as fin, open(dst, "wb") as fout:
        while chunk := fin.read(CHUNK_SIZE):
            digest.update(chunk)
            fout.write(chunk)
            copied += len(chunk)
    _check_source_stat(src, expected_size, expected_mtime_ns)
    if copied != expected_size:
        raise FreezeError(f"copied byte count mismatch for {src}: {copied} != {expected_size}")
    with dst.open("rb") as check:
        if hashlib.file_digest(check, "sha256").hexdigest() != digest.hexdigest():
            raise FreezeError(f"destination checksum mismatch for {dst}")
    os.chmod(dst, 0o444)
    return digest.hexdigest()


def _parse_catalog(catalog: str | Path) -> tuple[dict[str, Any], Path, int, list[tuple[str, int, int]]]:
    data = json.loads(Path(catalog).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise FreezeError("catalog must be a JSON object")
    source_raw = data.get("source")
    if not isinstance(source_raw, str) or not source_raw or not Path(source_raw).is_absolute():
        raise FreezeError(f"source must be an absolute directory path: {source_raw!r}")
    source_dir = Path(source_raw)
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise FreezeError(f"invalid source directory: {source_dir}")
    parent_steps = data.get("parent_steps")
    if not _is_int(parent_steps):
        raise FreezeError(f"invalid parent_steps: {parent_steps!r}")
    records = data.get("records")
    if not isinstance(records, list):
        raise FreezeError("catalog records must be a list")
    seen: set[str] = set()
    eligible: list[tuple[str, int, int]] = []
    for rec in records:
        if not isinstance(rec, dict):
            raise FreezeError("record must be an object")
        norm = _validate_rel_path(rec.get("path"))
        if norm in seen:
            raise FreezeError(f"duplicate record path: {norm}")
        seen.add(norm)
        elig, size_bytes, mtime_ns = rec.get("eligible_at_parent_step"), rec.get("size_bytes"), rec.get("mtime_ns")
        if not isinstance(elig, bool) or not _is_int(size_bytes) or size_bytes < 0 or not _is_int(mtime_ns):
            raise FreezeError(f"invalid record metadata for {norm}")
        if elig:
            eligible.append((norm, size_bytes, mtime_ns))
    if not eligible:
        raise FreezeError("empty eligible set")
    return data, source_dir, parent_steps, eligible


def freeze(catalog: str | Path, out: str | Path) -> dict[str, Any]:
    """Freeze eligible records from `catalog` into new directory `out`."""
    out_dir = Path(out)
    if out_dir.exists() or out_dir.is_symlink():
        raise FreezeError(f"destination already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        data, source_dir, parent_steps, eligible = _parse_catalog(catalog)
        manifest_files: list[dict[str, Any]] = []
        for norm, size_bytes, mtime_ns in eligible:
            cur = source_dir
            for part in PurePosixPath(norm).parts[:-1]:
                cur = cur / part
                if cur.is_symlink():
                    raise FreezeError(f"symlink in source path: {cur}")
            sha256 = _copy_verified(source_dir / norm, out_dir / norm, size_bytes, mtime_ns)
            manifest_files.append({"path": norm, "size_bytes": size_bytes, "mtime_ns": mtime_ns, "sha256": sha256})
        manifest: dict[str, Any] = {
            "source": str(source_dir),
            "parent_steps": parent_steps,
            "captured_utc": data.get("captured_utc"),
            "status": "FROZEN-COMPLETE",
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "source_catalog_status": data.get("status"),
            "catalog": str(Path(catalog).resolve()),
            "file_count": len(manifest_files),
            "total_bytes": sum(f["size_bytes"] for f in manifest_files),
            "files": manifest_files,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.chmod(manifest_path, 0o444)
        (out_dir / "COMPLETE").write_text("COMPLETE\n", encoding="utf-8")
        os.chmod(out_dir / "COMPLETE", 0o444)
        return manifest
    except Exception as exc:
        (out_dir / "FAILED").write_text(f"{exc}\n", encoding="utf-8")
        raise


def main(argv: list[str] | None = None) -> int:
    if not os.environ.get("SLURM_JOB_ID"):
        print("SLURM_JOB_ID must be set to run freeze_pool CLI", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(description="Freeze eligible pool checkpoints.")
    parser.add_argument("--catalog", required=True, help="Path to catalog JSON.")
    parser.add_argument("--out", required=True, help="New output directory.")
    args = parser.parse_args(argv)
    freeze(args.catalog, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
