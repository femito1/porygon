#!/usr/bin/env python3
"""Build a netv2.env file with the densetera mode hooks inlined and hash-pinned."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

HOOK_V22 = "# v22 ("
HOOK_PARKED = '{ [ "$G9_MODE" = p1tera ] && nv2_p1t_hold; };'
HOOK_PARKED_NEW = '{ [ "$G9_MODE" = p1tera ] && nv2_p1t_hold; } || { [ "$G9_MODE" = densetera ] && nv2_dtt_hold; };'
HOOK_PORYGON_PS = '[ "$G9_MODE" = p1tera ]; then export PORYGON_PS='
HOOK_PORYGON_PS_NEW = '[ "$G9_MODE" = p1tera ] || [ "$G9_MODE" = densetera ]; then export PORYGON_PS='
HOOK_P1_ELIF = '          elif [ "$G9_MODE" = p1tera ]; then\n'
HOOK_DTT_ELIF = '          elif [ "$G9_MODE" = densetera ]; then\n            nv2_dtt_config\n'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def validate_hex64(value: str, label: str) -> str:
    if not HEX64_RE.fullmatch(value):
        raise ValueError(f"{label} must be 64 hex characters, got {value!r}")
    return value.lower()


def replace_exact_once(text: str, target: str, replacement: str, label: str) -> str:
    count = text.count(target)
    if count != 1:
        raise ValueError(f"hook {label!r} expected 1 occurrence, found {count}")
    return text.replace(target, replacement, 1)


def build_env(base_path: Path, base_sha: str, config_sha: str, out_path: Path, helper_path: Path | None = None) -> None:
    expected_base_sha = validate_hex64(base_sha, "--base-sha")
    validated_config_sha = validate_hex64(config_sha, "--config-sha")

    if not base_path.is_file():
        raise FileNotFoundError(f"base file not found: {base_path}")
    actual_base_sha = sha256_file(base_path)
    if actual_base_sha != expected_base_sha:
        raise ValueError(f"base sha256 mismatch: expected {expected_base_sha}, got {actual_base_sha}")

    if helper_path is None:
        helper_path = Path(__file__).with_name("dense_mode.sh")
    if not helper_path.is_file():
        raise FileNotFoundError(f"helper file not found: {helper_path}")

    helper_text = helper_path.read_text(encoding="utf-8")
    helper_text = replace_exact_once(helper_text, "@CONFIG_SHA@", validated_config_sha, "@CONFIG_SHA@")
    if not helper_text.endswith("\n"):
        helper_text += "\n"

    text = base_path.read_text(encoding="utf-8")

    # 1. Insert helper inline before # v22 constants/notes section
    v22_idx = text.find(HOOK_V22)
    v22_count = text.count(HOOK_V22)
    if v22_count != 1 or v22_idx < 0:
        raise ValueError(f"hook {HOOK_V22!r} expected 1 occurrence, found {v22_count}")
    text = text[:v22_idx] + helper_text + text[v22_idx:]

    # 2. Add densetera to nv2_g9_parked hold conditional
    text = replace_exact_once(text, HOOK_PARKED, HOOK_PARKED_NEW, "nv2_g9_parked")

    # 3. Add densetera to PORYGON_PS mode set
    text = replace_exact_once(text, HOOK_PORYGON_PS, HOOK_PORYGON_PS_NEW, "PORYGON_PS")

    # 4. Add elif densetera branch calling nv2_dtt_config just before p1tera branch
    text = replace_exact_once(text, HOOK_P1_ELIF, HOOK_DTT_ELIF + HOOK_P1_ELIF, "elif p1tera")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build netv2.env with densetera mode hooks.")
    parser.add_argument("--base", required=True, type=Path, help="Path to netv2.env.base")
    parser.add_argument("--base-sha", required=True, help="Expected SHA256 hex of --base")
    parser.add_argument("--config-sha", required=True, help="Validated SHA256 hex of CONFIG.env")
    parser.add_argument("--out", required=True, type=Path, help="Output path for built netv2.env")
    args = parser.parse_args(argv)
    try:
        build_env(args.base, args.base_sha, args.config_sha, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"build_env.py error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
