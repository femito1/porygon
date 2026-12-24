"""rate.py DIR : after the short trials, the big network's learning rate and its share of the small one's steps (PREREG.md). Reads the trainers' logs only, no game result.
Rate: the one whose mean KL of an update (old to new policy, "kl") over the trial's second half is nearest to the small network's, in the logarithm. Steps: the ratio of the two median speeds there."""
import math
import re
import statistics as st
import sys
from pathlib import Path

D, RATES = Path(sys.argv[1]), ("7e-05", "5e-05", "3.5e-05")
LINE = re.compile(r"upd \d+ steps ([\d,]+) \(\+\d+\) sps (\d+) .* kl (\d+\.\d+) ")


def read(arm, rate):
    got = {int(m[1].replace(",", "")): (float(m[2]), float(m[3])) for m in LINE.finditer((D / arm / f"rate-{rate}" / "stdout.log").read_text())}
    rows = [got[s] for s in sorted(got)]
    rows = rows[len(rows) // 2:]
    assert len(rows) >= 8, (arm, rate, len(rows))
    return st.median(x for x, _ in rows), st.mean(x for _, x in rows)


speed, kl = read("small", "7e-05")
big = {r: read("big", r) for r in RATES}
rate = min(RATES, key=lambda r: abs(math.log(big[r][1] / kl)))
share = round(min(1.0, st.median(v for v, _ in big.values()) / speed), 2)
print(f"small: {speed:.0f} steps/s, kl {kl:.4f};", "; ".join(f"big {r}: {v:.0f} steps/s, kl {x:.4f}" for r, (v, x) in big.items()), f"-> rate {rate}, share {share}")
(D / "RATE").write_text(rate)
(D / "STEPS.tmp").write_text(str(share))
(D / "STEPS.tmp").rename(D / "STEPS")
