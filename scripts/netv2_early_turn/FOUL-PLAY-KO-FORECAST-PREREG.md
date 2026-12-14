# Replicate the first-person knockout forecast against Foul Play

Use 64 fresh mirrored team pairs in Gen 9 random battles with seed tag
8264893. Keep the same cooled 2.035B raw policy, exact Showdown build,
and 200k-iteration Foul Play suite from the previous knockout audit.
Use two live battle slots and four existing CPU cores. Run a separate
two-pair capture smoke at tag 8264892. Exclude that smoke from the
forecast evaluation. Require exact accepted-order replays, full outcome
and mirror audits, and fixed-iteration validation for every game.

Score every accepted ordinary non-Tera move Porygon selected through
turn 15. Use only the focal observation at the request plus the
selected move. The locked score is the largest product of estimated
KO-roll fraction, accuracy, and probability of moving first among
attacks with public-belief move presence at least 0.5. The outcome is
a direct knockout by the opposing active before the selected move
was attempted. Count any move that cannot be reconstructed, and report
whether such omissions contain outcome events.

The primary estimate is the threat-score ROC AUC minus the AUC of
ranking positions by lower active HP. Resample team pairs 2,000 times
with seed 8264891 to obtain a paired percentile 95% interval. Require
an AUC gain of at least 0.05 and a lower bound above zero to confirm
the extra ranking signal. Report precision and recall at the locked
score threshold of 0.75 and AUC on moves with active HP at most 35%
descriptively. Use the same benchmark implementation throughout.

This measures whether a legal forecast identifies an actual lost
turn against an independent opponent. A terminal intervention is a
separate test.
