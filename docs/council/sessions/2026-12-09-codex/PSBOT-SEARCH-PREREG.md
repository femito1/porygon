# Benchmark the released PSBot with search enabled

Play the raw cooled G9q 2.035B policy at temperature 0.5 against
the released PSBot checkpoint `learner_update_024381.pt` with the
upstream `mix-veto` rules from commit
`f55d7a25155dc8c811c46d9cd8345582cd7dab7b`. The PSBot bridge uses
88,000 iterations per sampled world with the default world count,
one helper, and a 15-second decision deadline. The same public
Foul Play revision used by the upstream bridge, its pinned random
battle set cache, and a Gen 9 engine with Tera and fixed iteration
support provide its search environment. The release checkpoint,
engine, and sets must match these SHA-256 digests.

- Checkpoint `eb2e5f9002a590d2f486623f7112d62d13d0d47dcc7a60fda1d8b3b2875ff9ea`
- Engine `7965d8b335b716f7d7e146fa93ad787160b65bd07a208ecd4bfaabc8d40e50d2`
- Sets `6a4b6fc8391d334e252001d8a48ec383159a7ccfdcab23830ab6def00aab793c`

Use the first 64 mirror pairs from the archived raw-vs-raw PSBot
benchmark, with the same team seed label
`porygon-psbot-primary-8264862` and focal policy seed 8264862.
Use the patched local Showdown revision `7b02eb3`. Verify the team
and player slots for every game against the archived control.
Run one local game at a time. Policy draws can diverge across arms
when the search changes the game trajectory.

Report the focal score against searched PSBot and its difference
from the same 64 pairs against raw PSBot, with ordinary 95%
intervals over pair averages. This estimates strength under the
specified search budget. Require a complete match, no wrong search
budgets, at least 95% of requested searches completed, and the
existing audit limits on illegal decisions and random fallbacks.
Publish the action audit and how often the search changed a
decision. Classify the searched comparison as above or below
parity only if its interval excludes 50%.

Keep the two-pair smoke at seed 8264910, using 10,000 iterations
per world, out of the analysis. The smoke verified 210 requests at
the set budget, 24 changes, and no rejected or fallback orders.
The bridge separately reproduced 46 upstream fixture requests with
zero differences. This benchmark measures Porygon raw against a
particular open opponent with search enabled and adds a direct
comparison beyond Foul Play.

[Raw protocol](PSBOT-RAW-PREREG.md)
· [Upstream search player](https://github.com/GuraseesWasNotAvailable/pokemon-showdown-rl/blob/f55d7a25155dc8c811c46d9cd8345582cd7dab7b/app/search_player.py)
