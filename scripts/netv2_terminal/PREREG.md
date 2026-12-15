# TERMINAL: does playing sampled worlds further, up to the end of the battle, pick better moves?

Written before any data except smoke runs (seeds 99xxxx, not used). Codex audited a first version (NO GO: too little power, a fixed rule that would
have closed the question while a useful gain was still possible, and simulator gaps); this version follows that audit and a second one (docs/council/sessions/2026-12-15-arena/audits/R41, R42).

**Data.** `scripts/netv2_ledger/terminal.py`, deployed network (sha 363404a1...), raw network at temperature 0.5 on both sides. Every decision of one
player per game (a move request with at least 2 moves of probability >= 0.01) becomes a root with probability 0.15. At each root every such move is
played to the end in 128 sampled worlds. "Truth": 128 more battles per move, to the end, from the true battle with independent dice.

**Methods.** Each picks the move with the highest estimate + 0.01 log(prior), the rule of the live search:
- BASE: the critic after 1 turn, 128 worlds. H2 ... H16: the critic after that many turns. END: the result of the battle.
- BLEND: a linear combination of turns 1, 2, 4, 8 and the end, fitted to truth by ridge regression on differences from the root's mean over its moves.

**Measure.** Truth of the method's pick minus truth of BASE's pick, 0 where they agree or the search is void; summed per game, divided by 0.15, averaged over all
games (games without roots count): the first-order gain in points per game if one player searched everywhere. Intervals from 10,000 bootstrap samples of games.

**Stage 1, pilot:** 40 shards of 25 games, seeds 8301000 + shard, truth for every move. It measures the spread, fits the BLEND (10 folds by shard for its own
score, then all pilot data for the frozen weights), and names ONE method for stage 2: the one with the highest estimate among H2 ... END and BLEND.
No claim is made from it and it closes nothing; all 40 shards are needed.

**Stage 2, confirmation:** new games, seeds 8401000 + shard; truth only for the picks of BASE and the named method, where they differ. The number of games is
fixed before the start so that the standard error is at most 0.36 points per game (80% power at +1 with a one-sided 2.5% test), in whole shards of 25, at most 40,000 games; if that limit binds, the standard error it gives is reported.
- **GO** to real games (registered separately) if the lower 95% bound is above 0.
- **CLOSED**, for this method, if the upper bound is below +1. Otherwise **OPEN**: reported as inconclusive.

A world counts only if every move's battle really ended in it. A root whose search is void counts as no gain (both methods would fall back to the network);
roots without truth must stay below 1%.

A stage is scored once, when at least 98% of its shards are complete with 25 games and no game error. A positive result is about one changed decision on
the raw network's paths: only a match can show that it wins games.

Also reported: BASE - raw policy (must be positive), the headroom (pick by one half of the truth, value by the other), the share of roots where the move
does not matter (identical truth for all moves), the gain where the pick changes, voids, refused first choices, playouts cut off before an end.
