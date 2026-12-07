# Early-only Lookahead2 against fixed-budget Foul Play

This experiment asks whether using Lookahead2 through public turn 15 changes the
incumbent raw policy's full-game score against Foul Play. Both arms use the same
cooled G9q-cd2030 checkpoint and raw temperature 0.5. The control uses margin
infinity and the treatment uses margin 0.0025 and eight sampled worlds when at
least two actions are available. There is no search after turn 15. The GPU scores
leaves for the treatment. Use the standard local duplicate-battle server and
Foul Play at a fixed 200,000 iterations per nominal second. Preserve the prior
schedule of two samples at 200,000 or four early samples at 100,000, including
the engine's single-option exception.

Play 1,000 duplicate pairs per arm, in ten fixed 100-pair blocks with the
same block seeds from tag 8264812. Rotate arm order by block. Verify client and
server results for every room, full ordered team swaps within each pair, full
team matching across arms, iteration logs, and the search window. Allow a
pre-game refusal with no room only if all planned games still finish. Any
missing or mismatched record fails the fixed-count comparison. The separate
two-pair smoke uses tag 8264811 and does not contribute to this test.

Report early minus raw mean score and a normal 95% interval on the 1,000
team-pair differences. Ties count 0.5. A lower bound above zero supports an
improvement against this frozen Foul Play budget. An upper bound below zero
supports harm. Otherwise report inconclusive. With a planning SD of 0.5 per
pair difference, the expected interval half-width is about 3.1 points. Small
effects may remain unresolved. Record the actual interval and compute time.

A passing smoke and free sequential benchmark scheduling are prerequisites.
No deployment follows from this test alone. A win would establish the effect
of early search for this specific checkpoint and benchmark. It would leave
the full-search comparison and direct Jaxcalibur matchup open.
