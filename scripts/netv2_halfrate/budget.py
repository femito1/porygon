"""What the trainer's logs and checkpoints of halfrate say, beside those of TERAMATCH's finished control (PREREG.md); no game result. Reading and checking are scripts/netv2_teramatch/budget.py's own.
budget.py DIR newest ARM STAGE, DIR check ARM STAGE : as there.
budget.py DIR end : EQUAL TIME, or NOT EQUAL TIME if the whole training times differ by more than 5%; both must have had the same decisions, and every update the learning rate of PREREG.md."""
import math
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.netv2_teramatch import budget as b  # noqa: E402

ARMS, RATE, LAST = ("control", "halfrate"), {"control": 7e-5, "halfrate": 3.5e-5}, 7e-6  # both cooldowns end at the same rate
LINE = re.compile(r"\bupd \d+ steps ([\d,]+) \(\+\d+\) .*? lr (\S+) pg")


def rate(arm, stage, step, start, length):
    """the learning rate that PREREG.md gives the update that ends at `step`; the cooldown goes down as half a cosine from step `start` on, for `length` steps"""
    if stage != "cd" or step <= start:
        return RATE[arm]
    return LAST + (RATE[arm] - LAST) * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - start) / length)))


def rates(arm, stage):
    """Every update that counts had the registered learning rate by the log (three digits), and the optimizer was left with that of the last one. Gives back the first and the last"""
    start, length = b.counters(b.D / arm / "second/final.pt")[0], int(os.environ.get("HR_CD", 5000000)) if arm == "halfrate" else 5000000
    had = {int(s.replace(",", "")): float(x) for s, x in LINE.findall((b.D / arm / stage / "stdout.log").read_text(errors="replace"))}  # after a restart the later line of a step counts
    steps = [x[1] for x in b.read(arm, stage)[0]]
    for s in steps:
        want = rate(arm, stage, s, start, length)
        assert abs(had[s] - want) <= 0.0051 * 10 ** math.floor(math.log10(want)), (arm, stage, "learning rate at", s, had[s], "instead of", want)
    left = {g["lr"] for g in torch.load(b.D / arm / stage / "final.pt", map_location="cpu", mmap=True, weights_only=False)["optimizer"]["param_groups"]}
    assert len(left) == 1 and abs(left.pop() / rate(arm, stage, steps[-1], start, length) - 1) < 1e-6, (arm, stage, "the optimizer's learning rate at the end")
    return had[steps[0]], had[steps[-1]]


def end():
    c, x = (b.spent(a, *b.BEFORE) for a in ARMS)
    sc, sx = (b.counters(b.D / a / "cd/final.pt")[0] - b.S0 for a in ARMS)
    fail = [sum(b.read(a, s)[1] for s in b.BEFORE) for a in ARMS]
    assert max(fail) <= 100, ("opponents that could not be loaded", fail)
    assert b.FEW or abs(sc - sx) <= 200000, ("not the same number of decisions", sc, sx)
    lr = {a: [rates(a, s) for s in b.BEFORE] for a in ARMS}
    off = max(c, x) / min(c, x) - 1
    print(f"{'EQUAL TIME' if off <= .05 else 'NOT EQUAL TIME (more than 5%)'}: control {c:.2f} h, halfrate {x:.2f} h ({100 * (x / c - 1):+.1f}%); control {sc / 1e6:.1f}M steps, halfrate {sx / 1e6:.1f}M; opponents not loaded: {fail[0]} and {fail[1]}; "
          + "; ".join(f"learning rate of {a}: " + ", ".join(f"{p:.2e} to {q:.2e}" for p, q in lr[a]) for a in ARMS))


if __name__ == "__main__":
    end() if sys.argv[2] == "end" else b.main()
