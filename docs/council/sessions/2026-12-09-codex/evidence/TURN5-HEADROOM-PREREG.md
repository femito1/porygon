# Turn-5 held-out action selection

The existing gate gained +0.19 percentage points at turn 5 with a 95%
interval of −0.92 to +1.29 points. That comparison exposed two actions per
overriding root and kept the opponent's initial choice fixed. This test
asks if high-ranking alternatives from several action families can yield
a reproducible gain once the opponent's order is resampled.

## Fixed design

Use 192 fresh original battles at seed `8264841` and the pinned November
Gen 9 simulator and FastEnv source from the Dense Tera run. The focal
G9q-cd2030 checkpoint has SHA256
`de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6`.
The continuing G9q opponent at 3,935,015,913 decisions has SHA256
`ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3`.
Both use raw temperature 0.5. Select the first simultaneous request at
public turn 5 before any order is committed.

The candidate list starts with the focal policy's sampled action. Then
append the highest-logit different legal action, where available, from
each family in this order: normal move, switch, Tera move. Selection uses
the focal first-person observation and mask. Break logit ties in action-index
order. An eligible root with a single candidate contributes zero difference.

Use 16 replicates per contrasted root. Draw one opposing order from the
frozen opponent policy for each replicate using a separate seed stream,
then share that order across all candidates. Share the simulator and
continuation actor seeds within each replicate. Use distinct RNG streams
across replicates. Continue both frozen raw policies to the terminal result.
Keep verified hidden-trapping corrections and an already accepted opponent
order. Use CPU batch 32, four CPUs in existing data-host allocation `1574525`,
and a three-hour cap. The eight-original smoke uses seed `8264840`, four
replicates, and batch eight. Exclude the smoke from the estimate.

## Primary estimate and gate

Pick the highest mean terminal scorer across replicates 0–7 and estimate
its paired gain over raw on replicates 8–15. Swap the two panels and take
the average held-out gain for the root. Selection ties prefer the earliest
candidate in the fixed order. Game ties score 0.5. Report the mean and
ordinary 95% interval across eligible root means, missing-root counts and
both one-way estimates. Check expected branches, terminal outcomes,
within-replicate seed and order matching, and duplicate seeds.

**PROMISING** requires a mean of at least +2.0 percentage points and a
95% lower bound above zero. **WEAK** means the upper bound is below +2.0
points. Otherwise report **INCONCLUSIVE**. A promising result supports
developing a first-person ranker for untouched roots and a second opponent.
A weak result applies to this menu and selection budget. The diagnostic
selector sees continuation outcomes from the same hidden position, so
live adoption requires a separate first-person validation.
