"""The two raw matches of PREREG.md. The shards are checked by scripts/netv2_teramatch/score.py (the same teams, both seats, the named networks); the scores are in percentage points above 50.
score.py shard FILE NET.pt FOE.pt SIGHT|MAIN7085 PAIRS : exit 0 if this shard is whole and is what its name says
score.py score DIR SHARDS PAIRS                        : the verdict, once every shard is there"""
import math
import sys
from pathlib import Path

SEEDS = {"SIGHT": 9160401, "MAIN7085": 9160402}


def mean(x):
    """points above 50 and the half-width of the 95% interval"""
    m = math.fsum(x) / len(x)
    return 100 * (m - .5), 196 * math.sqrt(math.fsum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


def verdict(s):
    """s: {opponent: the new network's score (0 to 1) of every pair}. A match with search is earned by beating both (lower ends above 0), and SIGHT by at least a point"""
    r = {o: mean(s[o]) for o in SEEDS}
    won = all(d - h > 0 for d, h in r.values()) and round(r["SIGHT"][0], 9) >= 1
    return "\n".join(["EARNS A MATCH WITH SEARCH" if won else "NO MATCH WITH SEARCH"] + [f"against {o}: {d:+.2f} [{d - h:+.2f}, {d + h:+.2f}], {len(s[o])} pairs" for o, (d, h) in r.items()])


if __name__ == "__main__":
    from scripts.netv2_teramatch.score import shard
    if sys.argv[1] == "shard":
        file, net, foe, name, size = sys.argv[2:]
        shard(file, net, foe, SEEDS[name], int(size))
    else:
        d, n, size = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        s = {}
        for o, seed in SEEDS.items():
            got = [shard(d / f"shards/{o}/shard-{k:04d}.jsonl", d / "net.pt", d / f"{o}.pt", seed, size) for k in range(n)]
            if sum(v for _, v in got) > .01 * 2 * n * size:
                sys.exit(f"VOID: too many void games against {o}")
            s[o] = [x for v, _ in got for x in v]
        print(verdict(s))
