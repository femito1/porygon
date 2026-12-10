# Checkpoint transfer against raw PSBot

Compare frozen G9q at 3,935,015,913 decisions with G9q cooldown at
2,035,041,391 decisions, using PSBot as the common opponent. The candidate
checkpoint SHA256 is
`ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3`.
The older checkpoint's archived reference scored 57.81% on this panel.
The candidate was already frozen for the early-turn experiments.

Reuse all 128 team pairs, simulator seed label, raw policy settings, focal
RNG seed, and PSBot checkpoint from the [reference](PSBOT-RAW-PREREG.md).
Require exact team, player, and seat agreement in every indexed game across
the two runs. Pair differences by the two team orientations. Use the mean
and ordinary 95% interval across the 128 pair differences. Keep the original
completion and invalid-choice checks and archive the candidate outcomes.
The separate candidate smoke uses seed 8264863 and two team pairs.

Advance to a fresh opponent panel if the gain is at least 2 percentage
points and the lower bound exceeds zero. Report regression if the upper bound
is below zero. Otherwise report inconclusive. This is a fixed matchup screen
against raw PSBot, using an already observed reference panel. A larger
comparison on fresh pairs and Foul Play would be needed before replacing
the deployment checkpoint.
