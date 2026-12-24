"""What the big network gets, from the trainers' logs only, no game result (PREREG.md).
rate.py DIR rate : after the short trials. RATE = the rate whose mean KL of an update (old to new policy, "kl") over the trial's second half is nearest to the small network's, in the logarithm.
                   STEPS = its share of the small one's steps to the half: the ratio of the two median speeds there.
rate.py DIR half : after both halves. FULL and COOL = the step numbers at which the big one's second part and cooldown end, so that both arms get the same time in all: the big one slows down as the pool
                   fills with wide networks, so the time spent is counted again. Time = steps / speed, with the median speed of every 50 updates (a pause or a busy machine does not count).
rate.py DIR end  : the time that each arm has had in all."""
import math
import re
import statistics as st
import sys
from pathlib import Path

D, RATES, S0, HALF, COOLDOWN = Path(sys.argv[1]), ("7e-05", "5e-05", "3.5e-05"), 5685054256, 150_000_000, 5_000_000
LINE = re.compile(r"upd \d+ steps ([\d,]+) \(\+(\d+)\) sps (\d+) .* kl (\d+\.\d+) ")


def read(arm, stage):
    """(steps after the update, its steps, speed, kl) of every update that counts: a restart goes back to a checkpoint, and what came after that checkpoint is dropped."""
    rows = []
    for line in (D / arm / stage / "stdout.log").read_text().splitlines():
        if not re.search(r"\bupd \d+ steps [\d,]+ \(\+", line):
            continue
        m = LINE.search(line)
        assert m and 0 <= float(m[4]) < 1 and float(m[3]) > 0, (arm, stage, "unreadable update", line[:200])  # nan, a cut line
        s, n = int(m[1].replace(",", "")), int(m[2])
        while rows and rows[-1][0] > s - n:
            rows.pop()
        assert not rows or rows[-1][0] == s - n, (arm, stage, "updates missing before", s)
        rows.append((s, n, float(m[3]), float(m[4])))
    return rows


def put(name, value):
    (D / f"{name}.tmp").write_text(str(value))
    (D / f"{name}.tmp").rename(D / name)


if sys.argv[2] == "rate":
    def tail(arm, rate):
        r = read(arm, f"rate-{rate}")
        r = r[len(r) // 2:]
        assert len(r) >= 8 and all(x[2] > 0 and 0 < x[3] < 1 for x in r), (arm, rate, len(r))
        return st.median(x[2] for x in r), st.mean(x[3] for x in r)
    speed, kl = tail("small", "7e-05")
    big = {r: tail("big", r) for r in RATES}
    rate = min(RATES, key=lambda r: abs(math.log(big[r][1] / kl)))
    share = round(min(1.0, st.median(v for v, _ in big.values()) / speed), 2)
    print(f"small: {speed:.0f} steps/s, kl {kl:.4f};", "; ".join(f"big {r}: {v:.0f} steps/s, kl {x:.4f}" for r, (v, x) in big.items()), f"-> rate {rate}{' (the edge of the grid)' if rate != RATES[1] else ''}, share {share}")
    put("RATE", rate)
    put("STEPS", share)
else:
    def spent(arm, *stages):
        """seconds of training in these stages, speed of the last 200 updates, last step number"""
        t = 0.0
        for stage in stages:
            r = read(arm, stage)
            for b in range(0, len(r), 50):
                t += sum(x[1] for x in r[b:b + 50]) / st.median(x[2] for x in r[b:b + 50])
        return t, st.median(x[2] for x in r[-200:]), r[-1][0]
    rate, last = (D / "RATE").read_text(), ("full", "cd") if sys.argv[2] == "end" else ()
    (ts, vs, _), (tb, vb, at) = spent("small", "warm", "rate-7e-05", "half", *last), spent("big", "warm", f"rate-{rate}", "half", *last)
    if last:
        extra = sum(spent("big", f"rate-{r}")[0] for r in RATES if r != rate)
        off = max(ts, tb) / min(ts, tb) - 1
        sys.exit(print(f"{'EQUAL TIME' if off <= .05 else 'NOT EQUAL TIME (more than 5%)'}, in all: small {ts / 3600:.1f} h, big {tb / 3600:.1f} h ({100 * (tb / ts - 1):+.1f}%), and {extra / 3600:.1f} h for the two rates not taken"))
    more = (ts + HALF / vs - tb) * vb
    assert more > 20_000_000, ("too little time left for the big one", more)
    full = at + round(more / 1e6) * 1_000_000
    print(f"to the half: small {ts / 3600:.1f} h, big {tb / 3600:.1f} h; now {vs:.0f} and {vb:.0f} steps/s -> big goes on for {(full - at) / 1e6:.0f}M steps to {(full - S0) / 1e6:.0f}M, cooldown {COOLDOWN * vb / vs / 1e6:.1f}M")
    put("COOL", round(COOLDOWN * vb / vs))
    put("FULL", full)
