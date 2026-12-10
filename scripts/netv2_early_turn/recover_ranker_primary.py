"""Recover the three failed records in the turn-five ranker primary cohort."""
import argparse
import gzip
import json
from pathlib import Path

from scripts.netv2_early_turn.audit import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("failed", "replay", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with gzip.open(args.failed, "rt") as stream:
        original = [json.loads(line) for line in stream]
    with args.replay.open() as stream:
        replay = [json.loads(line) for line in stream]

    game = 314
    failures = {"314:5:1:3", "314:5:6:0", "314:5:7:0"}
    if original[0] != replay[0] or original[0]["seed"] != 8264851:
        raise ValueError("replay config differs from the registered primary")
    for kind, key in (("root", "game"), ("original", "id")):
        first = [r for r in original if r["kind"] == kind and r[key] == game]
        second = [r for r in replay if r["kind"] == kind and r[key] == game]
        if first != second or len(first) != 1:
            raise ValueError(f"changed root or original trajectory ({kind})")
    repairs = {r["id"]: r for r in replay if r["kind"] == "continuation"}
    prior = {r["id"]: r for r in original if r["kind"] == "continuation" and r["id"].startswith("314:5:")}
    if len(prior) != 32 or repairs.keys() != prior.keys() or {k for k, r in prior.items() if "error" in r} != failures:
        raise ValueError("unexpected replay coverage or failure IDs")
    for key in prior:
        before, after = prior[key], repairs[key]
        if key not in failures:
            if before != after:
                raise ValueError(f"previously successful continuation changed: {key}")
        elif any(before[field] != after[field] for field in ("root_choices", "root_seed")):
            raise ValueError(f"forced choice or seed changed: {key}")
    merged = [repairs[r["id"]] if r["kind"] == "continuation" and r["id"] in failures else r for r in original]
    merged[-1] = {**merged[-1], "failures": 0}
    verdict = audit(merged)
    with args.out.open("x") as stream:
        for row in merged:
            print(json.dumps(row, allow_nan=False), file=stream)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
