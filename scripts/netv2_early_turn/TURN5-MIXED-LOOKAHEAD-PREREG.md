# Turn-five mixed Lookahead2 gate

The current gate commits to the most supported search move when that
move clears its advantage threshold. Compare it with drawing from the
solver's strategy restricted to moves that individually clear the same
threshold. For example, two complementary replies can be stronger as a
distribution than a predictable commitment to either one.

Use 600 fresh Gen 9 originals at seed 8264880, the pinned November
simulator and Gen 9 engine, and the checkpoints and Lookahead2 settings
from [the prior turn-five trial](TURN5-LOOKAHEAD-PREREG.md). Both originals
and continuations use the two frozen raw policies at temperature 0.5.
Select the first turn-five joint move request. Replay the focal view
through the production search player. The incumbent action and raw draw
come from the same search call that supplies the strategy.

Only after an actual incumbent override, retain search rows with positive
strategy mass and a value above the raw move's value by more than 0.0025.
Draw independently from the normalized retained strategy for each of eight
replicates. Otherwise keep the incumbent. Independently resample the
opposing order from its frozen policy per replicate. Keep the opposing
order, simulator seed and continuation policy seeds paired. Identical
incumbent and mixed actions contribute zero without new trajectories.
Record search fallbacks and the retained distribution.

Average terminal score differences by original battle, including zeros
for unchanged and missing roots. Ties score 0.5. Report an ordinary 95%
interval across the 600 originals and the counts of changed roots and
replicates. Advance to an external-opponent validation if the mean
increase is at least 0.5 percentage points and the lower bound exceeds
zero. Stop if the upper bound is below 0.5 points. Otherwise report
inconclusive. Require complete trajectories and no more than 2% search
fallbacks among eligible roots. Use one existing four-CPU step with A16
leaf scoring and a two-hour cap. The separate smoke uses 32 originals,
four replicates and seed 8264879, with at least one changed replicate and
zero fallbacks. The result concerns one early intervention under the
frozen continuation policies.
