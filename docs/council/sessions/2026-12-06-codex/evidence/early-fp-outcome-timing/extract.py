"""Verify the original benchmark inputs and export its matched outcomes as CSV."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from scripts.fastenv.audit_early_fp import compare, records


def extract(run, manifest):
    for name, expected in manifest["raw_sha256"].items():
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archived input hash mismatch for {name}")
    primary = run / "primary"
    if compare(primary, 100, 10, 15) != manifest["audit"]:
        raise ValueError("Primary terminal audit differs from the published result")

    for arm in (1, 2):
        for block in range(1, 11):
            directory = primary / f"arm-{arm}" / f"block-{block}"
            clients = {row["battle"]: row for row in records(directory / "results.jsonl")}
            battles = sorted(records(directory / "battles.jsonl"), key=lambda row: (row["pair"], row["game"]))
            for row in battles:
                client = clients[row["roomid"]]
                turns = row["turns"]
                if type(turns) is not int or turns < 0 or client["turns"] != turns:
                    raise ValueError(f"Client and server turn count mismatch for {row['roomid']}")
                yield arm, block, row["pair"], row["game"], turns, client["status"]


if __name__ == "__main__":
    run, manifest = map(Path, sys.argv[1:])
    rows = list(extract(run, json.loads(manifest.read_text())))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["arm", "block", "pair", "game", "turns", "outcome"])
    writer.writerows(rows)
