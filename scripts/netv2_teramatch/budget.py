"""What the trainers' logs and checkpoints of the two arms say (PREREG.md); no game result.
budget.py DIR newest ARM STAGE : "STEPS PATH" of the newest checkpoint of the stage that opens and whose update is in the log; "0 -" if there is none.
budget.py DIR check ARM STAGE  : the finished stage is whole (its log begins at its start network, misses no update and ends at its final network) and met the opponents it should have met.
budget.py DIR second : SECOND = the step number where tera's second stage ends, so that its first and second stage take as long as control's; its speed is the median of its last 200 updates.
budget.py DIR cool   : COOL = the steps of tera's cooldown, as long as control's, at the speed of its last 200 updates before it.
budget.py DIR end    : EQUAL TIME, or NOT EQUAL TIME if the whole training times differ by more than 5% (then there is no verdict).
--few: for a rehearsal with a handful of updates (fewer than 200 for the speed, any time up to 60% apart).
Time is counted as netv2_size/rate.py does: steps / speed, with the median speed of every 50 updates, so a pause does not count."""
import re
import statistics as st
import sys
from pathlib import Path

import torch

D, S0, FEW = Path(sys.argv[1]), 5685054256, "--few" in sys.argv
BEFORE = {"first": "{}.pt", "second": "{}/first/final.pt", "cd": "{}/second/final.pt"}
LINE = re.compile(r"upd (\d+) steps ([\d,]+) \(\+(\d+)\) sps (\d+) .* plf (\d+) mix ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)(?: |$)")
# shares of self-play, fixed networks, old versions and simple bots among the games of an update: the mean of SIGHT's 7,214 updates, and limits well outside its extremes (0.46-0.52, 0.29-0.38, 0.09-0.17, 0.02-0.07)
MIX, LOW, HIGH = (0.492, 0.340, 0.127, 0.041), (0.40, 0.23, 0.04, 0.0), (0.58, 0.45, 0.22, 0.12)


def counters(path):
    c = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["counters"]
    return int(c["steps"]), int(c["updates"])


def rows(arm, stage):
    """[update, steps after it, its steps, speed, failed loads, mix] of every update that counts, and how many opponents failed to load in the dropped ones: a restart goes back to a checkpoint, and what came after
    that checkpoint is dropped."""
    out, lost = [], 0
    for line in (D / arm / stage / "stdout.log").read_text(errors="replace").splitlines():
        if not re.search(r"\bupd \d+ steps [\d,]+ \(\+", line):
            continue
        m = LINE.search(line)
        assert m and float(m[4]) > 0, (arm, stage, "unreadable update", line[:200])
        s, n = int(m[2].replace(",", "")), int(m[3])
        while out and out[-1][1] > s - n:
            lost += out.pop()[4]
        out.append((int(m[1]), s, n, float(m[4]), int(m[5]), tuple(float(m[k]) for k in range(6, 10))))
    return out, lost


def read(arm, stage):
    """the updates of a finished stage, whole and with the right opponents, or an AssertionError"""
    r, lost = rows(arm, stage)
    (s, u), end = counters(D / BEFORE[stage].format(arm)), counters(D / arm / stage / "final.pt")
    assert stage != "first" or s == S0, (arm, "does not start at S0", s)
    assert r, (arm, stage, "no updates")
    for x in r:
        assert x[0] == u + 1 and x[1] - x[2] == s, (arm, stage, "updates missing before", x[:3], "after", (u, s))
        u, s = x[0], x[1]
    assert (s, u) == end, (arm, stage, "the log ends at", (s, u), "the network at", end)
    fail = sum(x[4] for x in r)
    assert fail <= 100, (arm, stage, "opponents that could not be loaded", fail)
    for x in r:
        assert all(a <= v <= b for a, v, b in zip(LOW, x[5], HIGH)), (arm, stage, "wrong opponents in update", x[0], x[5])
    mean = [st.mean(x[5][k] for x in r) for k in range(4)]
    assert all(abs(a - b) <= max(0.02, 0.07 / len(r) ** 0.5) for a, b in zip(mean, MIX)), (arm, stage, "wrong opponents on average", mean)
    return r, fail, lost, mean


def hours(r):
    return sum(sum(x[2] for x in r[b:b + 50]) / st.median(x[3] for x in r[b:b + 50]) for b in range(0, len(r), 50)) / 3600


def speed(arm, *stages):
    r = [x for s in stages for x in read(arm, s)[0]][-200:]
    assert len(r) == 200 or FEW, (arm, stages, "fewer than 200 updates", len(r))
    return st.median(x[3] for x in r)


def spent(arm, *stages):
    return sum(hours(read(arm, s)[0]) for s in stages)


def put(name, value):
    (D / f"{name}.tmp").write_text(str(value))
    assert (D / f"{name}.tmp").read_text() == str(value)
    (D / f"{name}.tmp").rename(D / name)


def main():
    what = sys.argv[2]
    if what == "newest":
        arm, stage = sys.argv[3:5]
        log = D / arm / stage / "stdout.log"
        logged = {int(x.replace(",", "")) for x in re.findall(r"\bupd \d+ steps ([\d,]+) \(\+", log.read_text(errors="replace"))} if log.exists() else set()
        for f in sorted((D / arm / stage / "run" / "checkpoints").glob("ckpt_*.pt"), reverse=True):
            try:
                s = counters(f)[0]
            except Exception as e:
                print(f"{f} does not open: {e!r}"[:300], file=sys.stderr)
                continue
            if s in logged:
                return print(s, f)
        print(0, "-")
    elif what == "check":
        r, fail, lost, mean = read(*sys.argv[3:5])
        print(f"{' '.join(sys.argv[3:5])}: whole, {len(r)} updates, {hours(r):.2f} h, median {st.median(x[3] for x in r):.0f} steps/s; opponents: self {mean[0]:.3f}, fixed {mean[1]:.3f}, old {mean[2]:.3f}, "
              f"bots {mean[3]:.3f}; not loaded: {fail} (and {lost} in updates that do not count)")
    elif what == "second":
        c, t, v, at = spent("control", "first", "second"), spent("tera", "first"), speed("tera", "first"), counters(D / "tera/first/final.pt")[0]
        assert c > t, ("control's main training was shorter than tera's first stage", c, t)
        end = at + round((c - t) * 3600 * v)
        print(f"main training: control {c:.2f} h; tera {t:.2f} h so far, now {v:.0f} steps/s -> its second stage ends at +{(end - S0) / 1e6:.1f}M steps")
        put("SECOND", end)
    elif what == "cool":
        c, v = spent("control", "cd"), speed("tera", "first", "second")
        print(f"cooldown: control {c:.2f} h; tera at {v:.0f} steps/s -> {c * 3600 * v / 1e6:.2f}M steps")
        put("COOL", round(c * 3600 * v))
    elif what == "end":
        (c, t), (sc, stt) = ([f(a) for a in ("control", "tera")] for f in (lambda a: spent(a, "first", "second", "cd"), lambda a: (counters(D / a / "cd/final.pt")[0] - S0) / 1e6))
        off = max(c, t) / min(c, t) - 1
        fail = [sum(read(a, s)[1] for s in BEFORE) for a in ("control", "tera")]
        assert max(fail) <= 100, ("opponents that could not be loaded", fail)
        print(f"{'EQUAL TIME' if off <= (.6 if FEW else .05) else 'NOT EQUAL TIME (more than 5%)'}: control {c:.2f} h, tera {t:.2f} h ({100 * (t / c - 1):+.1f}%); control {sc:.1f}M steps, tera {stt:.1f}M; opponents not loaded: {fail[0]} and {fail[1]}")
    else:
        sys.exit(f"unknown: {what}")


if __name__ == "__main__":
    main()
