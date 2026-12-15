# One exact turn of honest search: 63.4% against the raw network

Registered in [HONEST-PREREG.md](../../../../scripts/netv2_ledger/HONEST-PREREG.md). Live G9q network (4.970B) on both sides, temperature 0.5, 160 seat-swapped
team pairs per arm, all arms on the same team seeds.

| Arm | What the searcher knows | Score, 95% interval | Paired difference |
|---|---|---|---|
| Bound | true hidden teams, the opponent's real policy and forced switches | 71.88 [67.14, 76.61] | |
| Bound, both critics | the same, leaf = mean of both seats' critics | 66.88 [62.05, 71.70] | |
| TRUE-TEAMS | true hidden teams; replies from its own opponent-action head | 65.31 [60.71, 69.91] | −6.56 [−12.00, −1.13] against the bound |
| **HONEST** | **hidden teams drawn from what it has seen; replies from its own head** | **63.44 [58.62, 68.25]** | −1.88 [−7.36, 3.61] against TRUE-TEAMS |

**Verdict: PRIZE** (at least 58%, lower bound above 53%). One exact simulated turn, from the player's own information, is worth about
13 points against the network it is built on. Our previous one-turn search, lookahead2 (poke-engine, Nash solve, patched leaf), scored
53.17% against an earlier raw network. Knowing the opponent's real reply policy is worth about 6.6 points. Knowing the hidden teams is worth less than 2,
inside the noise.

**Caveats.** 2,048 of 269,344 honest forks (0.76%) fell back to the true hidden team (Illusion or a name the sampler could not match), and 352 (0.13%) failed and were dropped. Codex's audit
(rounds/R6-codex.md) lists smaller leaks that remain: the exact HP behind the public percentage, hidden sleep counters, the true PP of a sampled move that matches
a true unrevealed move, and choice locks carried over from the true state. The opponent is the raw network that also served as the base, so the gain against
other opponents, Foul Play above all, is not measured yet. The searcher took about 17 searched decisions per game, at roughly 60 one-turn forks each.

Evidence: [evidence/honest](evidence/honest), [evidence/oracle](evidence/oracle). Comparison script: `scripts/netv2_ledger/compare.py`.

## Rebuilt from the player's stream alone (IMPORT-PREREG.md), 2026-12-15

The same search, with every fork rebuilt from the focal player's message stream by `importer.js` (no simulator state behind it), on the
same 160 team pairs: **63.44% [58.54, 68.33]**, paired difference from HONEST **0.00 [−4.26, +4.26]**. PRIZE, and the importer is fit for
play against outside opponents under the registered rule. 71 of 242,304 forks failed (repeated move rejections) and 1,952 (0.8%) were dropped because no
consistent world could be drawn. Codex's audit (rounds/R8-codex.md) found no leak in the search path. Its fidelity fixes 1 to 3 (own stat spreads, legality after the draw, toxic and sleep
counters) went into importer v2 after this run.

## Correction, 2026-12-15

On 1,280 new pairs the search scored 59.34 [57.55, 61.12] pooled (OVERNIGHT-RESULT.md), so its gain over the raw network is about +9 points, not +13.
The levels in this file come from 160 pairs and run high.
