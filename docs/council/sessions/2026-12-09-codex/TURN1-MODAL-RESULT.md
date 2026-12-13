# Turn-one modal forecast terminal result

**Stop this version under the registered rule.** The modal forecast changed
159 of 512 opening moves (31.1%). Across all 512 originals, including the
unchanged openings, the terminal-score effect was **−0.59 percentage points**
with an ordinary 95% interval of **−1.88 to +0.71**. The upper bound was
below the registered one-point threshold for a useful effect. The interval
includes zero.

The full run produced 2,544 terminal continuations with zero trajectory
failures. On the changed openings alone, the sampled-action branches won
670 of 1,272 games and the forecast-action branches won 646 of 1,272 games.
Their paired difference was −1.89 percentage points. This is descriptive
because the primary denominator includes unchanged openings.

This extends the lead-only forecast study to real six-Pokémon continuations.
The predictor chose between two normal moves using immediate HP swing in a
single hypothetical opposing set. The continuations used the complete teams
and the frozen 2.035B and 3.935B policies. The result closes this choice rule
at the tested threshold, with no external-opponent strength measurement.

[Registered protocol](../../../../scripts/netv2_early_turn/TURN1-MODAL-PREREG.md)
· [Paired records and audit](evidence/turn1-modal)
