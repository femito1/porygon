# DIVERSITY, stage 1: result (scored once, 2026-12-24)

**YES by the rule, and smaller than 1 point.** Training against one kind of stranger carries over to the other kind on average: **M = +0.39 points, h = 0.38**. The lower bound
(+0.01) is only just above zero, and the upper bound (+0.77) is below the 1 point that was fixed beforehand as the smallest gain that matters.

15 runs of 20M decisions (5 blocks, 3 arms), 55 cells of 20,000 pairs, 550 shards, no cell replayed for void games. s = 0.398, so n = 5: no more blocks were needed.

| L per block | b01 | b02 | b03 | b04 | b05 |
|---|---|---|---|---|---|
| points | +0.78 | -0.16 | +0.77 | +0.35 | +0.23 |

| number (points of win rate, raw networks) | mean | one-sided 95% bounds | guard bound |
|---|---|---|---|
| H - O vs G9s (trained on the human kind, judged by the scratch kind) | +0.38 | -0.16, +0.91 | +1.37 |
| S - O vs P4 (trained on the scratch kind, judged by the human kind) | +0.41 | -0.04, +0.85 | +1.24 |
| H against O, minus 50 | **-0.39** | -0.67, -0.11 | +0.13 |
| S against O, minus 50 | -0.05 | -0.24, +0.15 | +0.32 |
| H - O vs G9P4 | -0.26 | -0.71, +0.19 | +0.58 |
| S - O vs G9P4 | +0.30 | -0.34, +0.93 | +1.47 |
| H - O vs P4 (its own stranger) | +0.87 | +0.32, +1.41 | +1.88 |
| S - O vs G9s (its own stranger) | +0.96 | +0.29, +1.63 | +2.21 |

No guard blocks the YES (all six guard bounds are above 0). "In both directions" is not shown.

## Reading
- **Strangers teach something, mostly about themselves.** An arm gains about 0.9 on the stranger it trains against and about 0.4 on the other one.
- **The YES is weak.** It holds at the registered one-sided 5% level by 0.01 points. The usual two-sided 95% interval of the five values, computed afterwards, is [-0.10, +0.89]
  and includes zero.
- **It is not general strength.** Against its own line, H is 0.39 points weaker than the control (one of several numbers, not corrected for that), S is level, and against G9P4,
  the only opponent near its level, neither arm shows a gain.
- It covers these two kinds of stranger, raw networks, 20M decisions and 32% of the games. Whether the gain grows with longer training is not known.
- RARE's raw gain of 2 points was mostly missing with the search. A raw gain of 0.4 may be too.

## What follows
The rule lets stage 2 (the mix) start; it does not say when. **It is not started now.** The bound of 0.77 is below the threshold that PLAN.md called too small to rebuild the recipe
for, and blends that differ by a few tenths of a point cannot be told apart with four to five seeds each when the spread between runs is 0.4. This is a decision about compute, taken after the
result, and not part of the rule.

First the registered trend: the checkpoints at +5M, +10M and +15M are saved for all 15 runs. If L clearly grows with training, a longer dose is worth testing before any mix. They
are played once the SIGHT matches free the machines, and they decide nothing about the verdict above.

## Deviations and incidents
- The match program was repaired after three crashes of one shard (b02 O-G9s, shard 5), before any score: PREREG.md, "Change of 2026-12-24".
- One shard (b04 O-G9P4, shard 7) was played but saved without the simulator's version while the shared disk was slow; the check refused it and it was played again on the same seeds.
