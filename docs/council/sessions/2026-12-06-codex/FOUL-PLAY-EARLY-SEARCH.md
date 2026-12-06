# Testing early-only search against fixed-budget Foul Play

The archived all-turn LA2-2030 benchmark logged 35,076 searches against Foul Play.
Through public turn 15 it logged 17,197 searches and 3,761 of the 7,470 overrides.
That window accounts for 65.6% of recorded engine expansion CPU time and 54.4% of
the sum of logged search elapsed times. The elapsed sum can overlap across battles.
These measurements describe the original games and give a rough cost profile.
A policy change can alter both the positions it visits and total wall time.
[Source logs and sums](evidence/foul-play-early-search-cost.json).

The existing Lookahead2 player now accepts `through_turn=15`. It uses the usual
policy sample and margin rule through turn 15, inclusive, then plays the raw policy.
The incumbent settings and checkpoint give a clean first test because their
search configuration is known. The normal benchmark loader resolved the frozen
checkpoint and reported the requested cutoff, eight worlds and 11 workers in a
cluster CPU smoke. Use the same checkpoint, temperature 0.5, margin
0.0025, eight worlds and 11 workers in the early arm. Use `margin=inf` on the same
player as the raw arm. Keep the current Foul Play iteration wrapper at 200,000
iterations per nominal second and verify each block's iteration log.

Proposed first comparison is 1,000 fresh duplicate pairs per arm, ten 100-pair
blocks, rotating arms as the slot runner does. Freeze a fresh team seed, server
build, code, checkpoint and engine before collection. The primary contrast is
early-only minus raw terminal score across all games. Require both complete
denominators, verified swapped teams within each pair and matching ordered full
team sets across arms. The existing slot report's common-ID intersection alone
does not verify that. Preserve deviations and treat a wide paired interval as
inconclusive. Report actual wall time, engine CPU time and per-turn search counts
alongside the score. Final-length groups can be shown as descriptive diagnostics.

A follow-up with full search on matched teams would estimate how much strength the
cutoff gives up and how much compute it saves. The historical all-turn score on a
different team draw cannot supply that paired contrast. At the prior all-turn
benchmark's 3.01 hours per 500 pairs, 1,000 pairs cost about six slot hours per arm
as a rough planning reference. The early and raw arms could be faster. This is
prepared for the fixed-budget harness, pending a full integration smoke and a free
benchmark slot. The held Tera evaluation already has a slot claim.
