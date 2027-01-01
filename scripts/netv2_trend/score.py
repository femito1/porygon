"""score.py DIR NETS SIGHT.pt P3.pt : the trend of PREREG.md, once every shard is there. NETS: one line per network, DECISIONS FILE. The shards are checked by netv2_teramatch/score.py (the same teams, both seats, the named networks)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SEEDS, SHARDS, PAIRS = {"SIGHT": 9140301, "P3": 9140302}, 8, 400
T14 = 2.1447866879  # 97.5% point of Student's t with 14 degrees of freedom


def line(x, y):
    """slope and its standard error from the scatter of the points"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - x.mean()
    b = (d @ y) / (d @ d)
    r = y - y.mean() - b * d
    return b, math.sqrt(r @ r / (len(x) - 2) / (d @ d))


def report(steps, s, rng=None, draws=2000):
    """steps: decisions of each network; s: {opponent: array [network, pair of games] of the pairs' mean scores (0 to 1)}"""
    x, each = np.asarray(steps, float) / 1e8, {o: 100 * v.mean(1) - 50 for o, v in s.items()}
    y = np.mean(list(each.values()), 0)
    b, se = line(x, y)
    assert len(x) == 16, "the t-value is the one for 16 networks"
    lo, hi = b - T14 * se, b + T14 * se
    rng, d = rng or np.random.default_rng(0), x - x.mean()
    boot = [np.mean([d @ (100 * v[:, rng.integers(0, v.shape[1], v.shape[1])].mean(1)) for v in s.values()]) / (d @ d) for _ in range(draws)]
    out = ["RISING" if lo > 0 else "FALLING" if hi < 0 else "NO TREND SHOWN",
           f"slope {b:+.3f} [{lo:+.3f}, {hi:+.3f}] points per 100M decisions (95%, from the scatter of the 16 networks); over the whole {100 * (x[-1] - x[0]):.0f}M: {b * (x[-1] - x[0]):+.2f} [{lo * (x[-1] - x[0]):+.2f}, {hi * (x[-1] - x[0]):+.2f}]",
           f"from resampled teams: [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]"]
    for o, v in each.items():
        bo, so = line(x, v)
        out.append(f"against {o}: slope {bo:+.3f} [{bo - T14 * so:+.3f}, {bo + T14 * so:+.3f}]")
    out += [f"{int(t) / 1e6:9.1f}M  " + "  ".join(f"{o} {each[o][i]:+6.2f}" for o in each) + f"  mean {y[i]:+6.2f}" for i, t in enumerate(steps)]
    return "\n".join(out)


def main(folder, nets, sight, p3):
    from scripts.netv2_teramatch.score import shard
    rows = [x.split() for x in Path(nets).read_text().splitlines()]
    s = {o: np.full((len(rows), SHARDS * PAIRS), np.nan) for o in SEEDS}
    for i, (step, file) in enumerate(rows):
        for o, foe in (("SIGHT", sight), ("P3", p3)):
            void = 0
            for k in range(SHARDS):
                won, lost = shard(Path(folder) / f"{step}-{o}/shard-{k:04d}.jsonl", file, foe, SEEDS[o], PAIRS, (True, o == "SIGHT"))
                void += lost
                s[o][i, k * PAIRS:(k + 1) * PAIRS] = won
            if void > .01 * 2 * SHARDS * PAIRS:
                sys.exit(f"VOID: {step} against {o}: {void} games")
    assert not any(np.isnan(v).any() for v in s.values())
    print(report([int(x[0]) for x in rows], s))


if __name__ == "__main__":
    if sys.argv[1] == "shard":  # shard FILE NET FOE.pt SIGHT|P3: exit 0 if this shard is whole and is what its name says
        from scripts.netv2_teramatch.score import shard as whole
        whole(sys.argv[2], sys.argv[3], sys.argv[4], SEEDS[sys.argv[5]], PAIRS, (True, sys.argv[5] == "SIGHT"))
    else:
        main(*sys.argv[1:])
