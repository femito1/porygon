"""Audit and score the registered Focus Sash turn-one simulator probe."""
import argparse
import gzip
import json
from pathlib import Path

from scripts.netv2_early_turn.audit import interval


def events(lead):
    actual, control = lead["actual"], lead["without"]
    if lead["sash"] != (control is not None) or (actual["usedSash"] and control is None):
        raise ValueError("incorrect item intervention")
    return {
        "sash_leads": lead["sash"],
        "sash_activations": actual["usedSash"],
        "sash_prevented_faint": bool(control and actual["usedSash"] and not actual["fainted"] and control["fainted"]),
        "sash_enabled_move": bool(control and actual["usedSash"] and actual["moved"] and not control["moved"]),
        "foe_fainted_only_with_sash": bool(control and lead["foeFainted"] and not lead["foeFaintedWithout"]),
        "foe_fainted_only_without_sash": bool(control and not lead["foeFainted"] and lead["foeFaintedWithout"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path)
    args = p.parse_args()
    with gzip.open(args.paths, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if [row["pair"] for row in rows] != list(range(2048)):
        raise ValueError("incomplete or duplicate pair IDs")
    series = {}
    for row in rows:
        if row["seed"] != [8264870 >> 16, 8264870 & 65535, row["pair"], 0] or len(row["leads"]) != 2:
            raise ValueError(f"wrong seed or lead count in pair {row['pair']}")
        a, b = map(events, row["leads"])
        for key in a:
            series.setdefault(key, []).append((a[key] + b[key]) / 2)
    result = {}
    for key, values in series.items():
        mean, bounds = interval(values)
        result[key] = {"count": round(2 * sum(values)), "rate": mean, "normal_ci95_by_pair": bounds}
    print(json.dumps({"pairs": len(rows), "lead_positions": 2 * len(rows), "events": result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
