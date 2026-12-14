# Critic timing after a forced switch

The existing critic's Brier score was 0.20608 on the forced-switch request
and 0.20747 after averaging predictions from the incoming Pokémon's branch.
The paired improvement was −0.00139, with a 95% interval from −0.00305
to +0.00026. The upper end of the interval is below the registered
0.002 improvement needed for an action-ranking test. Keep the current
critic timing in Lookahead2.

The frozen 2.035B policy faced the frozen local 605M checkpoint in
256 battles. The first qualifying forced switch through turn 15
occurred in 204 originals. All 1,632 continuations finished and reached
a regular request before ending. For each original, we scored each
four-rollout post-entry mean against the terminal results from the
other four draws. The archive contains the run source revision, times,
smoke and primary traces, and the verdict. A separate calculation from
the terminal traces reproduced both Brier scores and their difference.

The experiment measures probability accuracy for a frozen replacement
policy against a weaker in-family opponent. It leaves open whether
rollouts can help choose between individual replacements or against
Foul Play.

[Registered method](../../../../scripts/netv2_early_turn/FREE-ENTRY-VALUE-PREREG.md)
· [Evidence](evidence/free-entry-value/)
