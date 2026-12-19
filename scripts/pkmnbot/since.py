"""The live bot's record from one battle on, against its record before it: python -m scripts.pkmnbot.since RESULTS.jsonl FIRST_NUMBER
The account's own win-loss count mixes all versions, and who is online changes from day to day. So: for each opponent the new share of wins against the old one, and their difference
weighted by n1 n0 / (n1 + n0) as in TRIAL-PREREG.md. Opponents that only one version met are shown and left out. Other bots change too: an old record is a weaker yardstick than a split of the same hours.
Fixed 2026-12-19, when the first battle was being played: looked at for a conclusion once, at 1,500 new battles; before that only for crashes and lost time."""
import json
import math
import sys
from collections import defaultdict

LOOK = 1500


def main(path, first):
    foes, n = defaultdict(lambda: ([], [])), [0, 0]
    for r in map(json.loads, open(path)):
        new = int(r["battle"].rsplit("-", 1)[1]) >= int(first)
        foes[r["opponent"]][new].append({"win": 1.0, "loss": 0.0}.get(r["outcome"], 0.5))
        n[new] += 1
    print(f"{n[1]} battles from number {first} on, {n[0]} before")
    if n[1] < LOOK:
        print(f"too early for a conclusion: that comes at {LOOK}")
        return
    top = var = weight = 0.0
    for foe, (old, new) in sorted(foes.items(), key=lambda x: -len(x[1][1])):
        show = lambda x: f"{len(x):5d} {100 * sum(x) / len(x):5.1f}%" if x else f"{0:5d}      -"
        print(f"  {foe:24s} before {show(old)}   now {show(new)}")
        if old and new:
            a, b = len(old), len(new)
            w, p = a * b / (a + b), (sum(old) + sum(new)) / (a + b)
            top, var, weight = top + w * (sum(new) / b - sum(old) / a), var + w * w * p * (1 - p) * (1 / a + 1 / b), weight + w
    if weight:
        print(f"now - before, within opponents: {100 * top / weight:+.2f} +- {196 * math.sqrt(var) / weight:.2f} points")


if __name__ == "__main__":
    main(*sys.argv[1:3])
