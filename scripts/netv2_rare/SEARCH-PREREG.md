# RARE with the search: does the gain survive, and is the network better than the live one?

Written 2026-12-20, before any game of this test. A smoke test of one pair per arm and opponent, on other seeds (8289000, 8289500), only checks that the program runs and what it costs.

**Why.** The raw rare network stands about 2 points above seven blind networks against P4 (RARE-RESULT.md). The live bot does not play raw: it searches. The search could already find what the lessons teach (gain gone), or build on it (gain stays).
The primary rule (PREREG.md) says the search with the rare network is tested next, Foul Play style, then in the arena. 504 pairs against Foul Play give about +-3.7 points, which cannot see a gain of 2. So this larger test comes first; Foul Play and the arena follow only if it passes. This order is a change to PREREG.md, made before any game.

**Arms.** The same program and settings as the live bot (council/fpreplay4-20261218/code: 64 worlds, 8 turns, `--mean --fast`, P4 in every odd world); only the network differs.
One difference to live play: the live bot stops a search after 19 s, here every search is finished. Its slowest decisions take 4 to 8 s, so that limit rarely matters.

| arm | network | sha256 |
|---|---|---|
| rare | RARE, with lessons, 5.449 billion steps | 00adba5e66902003 |
| blind | G9q at 5.450 billion steps, no lessons; raw 73.65 against P4, near the blind mean of 73.48 | c77985ba1078bfd6 |
| live | S, the network the live bot plays now | 363404a17d7a2527 |

**Opponents**, half the games each, both with their own search (4 turns, 32 worlds):
- P3 (620146b08a5302ff): human-trained. It was in the training pool of `rare` and `blind`.
- J (d4cab2e4988a70ae): G9P4 at 3.085 billion steps, about as strong as S (S wins 53% raw). Neither network trained against it.

Why not RARE's own control as `blind`: it is the closer match (same start, seed and pool), but it is known to be 0.31 below the blind mean raw, which would favour `rare`. g5450 is 0.17 above it, which does not.

P4 is no opponent here: it is inside our search. J started from P4, so the search knows its relative; that holds for all three arms alike.

**Size.** 250 shards x 8 duplicate pairs for each opponent and arm: 4,000 pairs an arm, 12,000 in all. Seeds 8281000-8281249 (P3) and 8281500-8281749 (J), the same teams for all arms. Expected half-width of a difference at 97.5%: 1.2 points if the pairs vary as in the search test PERSONA, 1.4 if as in the raw RARE test (against J it is not known). A true gain of 2 is then found 92 or 81 times in 100, a true gain of 1 only 34 or 25 times.

**Score**, once (`search_score.py`), when all shards are done. If the matches have ended for good with shards missing (`closed`): only with at least 98% of the pairs complete in all three arms against each opponent, and then also printed as if every missing pair had gone fully one way. Otherwise no verdict. Each opponent has weight one half. No look at wins before that.

**Rule.** Two questions, each with a 97.5% interval on the paired difference:
1. rare minus blind: **CARRIES** (the searching bot is better with the lessons, against these two opponents) if the lower end is above 0; NOT if the upper end is below +1; otherwise OPEN.
2. rare minus live: **BETTER THAN LIVE** if the lower end is above 0; NOT if the upper end is below +1; otherwise OPEN.

What follows:
- BETTER THAN LIVE, whatever question 1 says: Foul Play at 200,000 iterations as a check for harm, then a randomised trial in the arena. No switch of the live network from this test alone.
- CARRIES but not BETTER THAN LIVE: the live network was cooled (small learning rate at the end) and `rare` was not. Then `rare` is cooled for 5 million steps and meets `live` again on new seeds, under its own rule.
- Neither: the live network stays. The repeat (REPEAT-PREREG.md) then only answers a question about raw networks.

**Limits.** One blind network: two blind networks differ by chance (sd 0.47 raw), and the interval covers the games, not that. One training run with lessons until the repeat is done. A shard where a game broke is played again with the same seeds, without anybody seeing a result, until it is complete or the workers give up (three broken shards in a row); a shard missing in one arm is left out of all three.
Both opponents are ours or human clones, not arena bots.

**Diagnostic, no rule:** the same three networks raw (temperature 0.5) against P3 and J, 20,000 pairs each, seeds 8291000 and 8291500. CARRIES alone does not say what the search does to the gain, since the +2 was measured against P4; raw and searched differences against the same opponents do.

**Checked by Codex (@Inui) before launch**, 2026-12-20: no blocker. Taken in: the retry rule as the program really does it, no verdict before the end, malformed shards refused, both power figures, what CARRIES means, the 19 s limit, the raw diagnostic. Not taken in: RARE's own control as the blind arm (reason above).
