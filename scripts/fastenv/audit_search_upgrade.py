"""Read an audited, fixed-size search checkpoint comparison."""
import argparse
import json
import math
import statistics
from pathlib import Path

from audit_early_fp import read_block


def compare(run, pairs, blocks, smoke):
    if (run / "HARNESS_FAIL").exists():
        raise ValueError("harness failed")
    arm = run / "arm-1"
    if {p.name for p in arm.glob("block-*")} != {f"block-{b}" for b in range(1, blocks + 1)}:
        raise ValueError("unexpected or missing block")
    scores = []
    searches = [0, 0]
    seconds = 0
    for b in range(1, blocks + 1):
        d = arm / f"block-{b}"
        records, _ = read_block(d, pairs, against_foul_play=False)
        scores.extend(records[i][1] for i in range(pairs))
        summary = json.loads((d / "summary.json").read_text())
        seconds += summary["seconds"]
        for i, side in enumerate(("a", "b")):
            stats = summary[f"search_stats_{side}"]
            if stats["searched"] < 1 or stats["fallbacks"] / stats["decisions"] > 0.02:
                raise ValueError(f"unusable search statistics for block {b}, side {side}")
            searches[i] += stats["searched"]
    result = {"status": "SMOKE-PASS" if smoke else "COMPLETE", "pairs": len(scores),
              "games": 2 * len(scores), "searches": searches, "gameplay_seconds": seconds}
    if not smoke:
        mean = statistics.mean(scores)
        radius = 1.96 * statistics.stdev(scores) / math.sqrt(len(scores))
        lo, hi = mean - radius, mean + radius
        result.update(candidate_score=mean, ci95=[lo, hi],
                      decision="VALIDATE" if lo > 0.5 else "KEEP" if hi < 0.5 else "UNRESOLVED")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.pairs < 2 or a.blocks < 1:
        p.error("at least two pairs per block and one block required")
    print(json.dumps(compare(a.run, a.pairs, a.blocks, a.smoke), indent=2))


if __name__ == "__main__":
    main()
