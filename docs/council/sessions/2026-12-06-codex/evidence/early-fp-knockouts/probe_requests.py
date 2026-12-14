"""Emit retrospective probes for the labelled direct KOs in exact replays."""
import gzip
import json
from pathlib import Path
import sys

from scripts.netv2_early_turn.early_ko import early_events


def rows(path):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt") as stream:
        return [json.loads(line) for line in stream]


replays = {row["id"]: row["inputlog"] for row in rows(Path(sys.argv[1]))}
for row in rows(Path(sys.argv[2])):
    assert row["ok"] and row["exact"]
    for side in ("p1", "p2"):
        _, events, _ = early_events(row["streams"][side], row["choices"][side], side)
        for turn in events:
            print(json.dumps({"id":row["id"], "side":side, "turn":turn, "inputlog":replays[row["id"]]}))
