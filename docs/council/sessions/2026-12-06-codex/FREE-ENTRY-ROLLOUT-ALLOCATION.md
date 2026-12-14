# How many continuations should each early-game root get?

Eight paired draws per eligible root were close to the estimated
minimum-variance allocation in the 240-game matched-replacement
pilot. Roughly 73% of the variance of the eight-draw estimate came
from differences between rollout seeds within a root. The model's
point optimum was approximately seven paired draws.

| Draws per eligible root | Originals at the same turn budget | Projected 95% half-width |
|---:|---:|---:|
| 2 | 570 | 1.94 percentage points |
| 4 | 391 | 1.73 percentage points |
| 6 | 297 | 1.68 percentage points |
| 8 | 240 | 1.68 percentage points |
| 12 | 173 | 1.72 percentage points |
| 16 | 135 | 1.79 percentage points |

The projections decompose root-average variance into a between-root
component and a within-root component that shrinks with more draws.
An original pays its full game length. A paired continuation pays
the two branches' remaining turns when a request qualifies. The fixed
budget is the pilot's 33,092 simulated turns. This proxy ignores
differences in inference batching, forced requests, and startup time.
The bootstrap ratio of projected interval widths for four draws
versus eight was 0.96 to 1.11, so either allocation can plausibly be
slightly better.

Under the pilot variance and eight draws per root, a two-sided 5%
screen needs about **1,384 originals** for 80% power at a true
one-point effect, or **5,536** for a half-point effect. These are
planning estimates for this experiment. Improving the pairing can
reduce the within-root term and therefore the games required to
validate a small change.

[Matched-replacement trial](FREE-ENTRY-TERMINAL-RESULT.md)
· [Allocation calculation](../../../../scripts/netv2_early_turn/rollout_allocation.py)
· [Computed projections](evidence/free-entry-terminal/ALLOCATION.json)
