# PERSONA: whom should our search expect to play against?

Written 2026-12-16, before any game of this test. (A first version, REPLY, tested only the temperature against our own network as opponent. Codex's review, `audits/R45-reply.md`, asked for a
control of the measurement; the control showed that this opponent is nothing like the arena. It was replaced before any of its games was played.)

**Why.** `replies.py` scores how well the simulated opponent predicts the orders that opponents really gave. Sets are drawn as in the search; nothing is fitted to any bot. Log loss with 5% uniform;
"surprise" = share of the real orders with a probability below 2%.

| opponent | simulated by | log loss | surprise |
|---|---|---|---|
| our network at temperature 0.5 (control: the assumption is true) | our network, 0.5 (as now) | 0.73 | 2% |
| our network with a 4-turn search | as now | 0.79 | 3% |
| **arena bots**, 11,091 orders, 399 games | as now | 1.44 | 15% |
| arena bots | our network at temperature 1 | 1.31 | 9% |
| arena bots | network trained on human games only (P4) at 1 | 1.23 | 3% |
| arena bots | **half of each** | **1.14** | 2.5% |
| human-trained network with a 4-turn search | as now | 1.50 | 15% |

The same order holds for each of the six bots met most. So the search plans against a copy of itself, and the arena does not play like that.

**Arms**, all 64 worlds, 8 turns, mean of our critic, our own moves by our network at 0.5:
- R55: as now.
- R11: the simulated opponent is our network at temperature 1.
- MIX: in even worlds our network, in odd worlds P4, both at temperature 1. One and the same player for the whole of a world.

**Opponent**: the human-trained network P3 (other, fewer games than P4; the start of our main run) with its own 4-turn search in 32 worlds (its own critic). By the table it surprises us as often as the arena does.
P3 and P4 are relatives, which favours MIX here. Foul Play, which shares nothing with us, is therefore part of the decision.

**Size**: 125 shards x 8 = 1,000 seat-swapped pairs per arm, seeds 8268600 + shard, at least 98% complete, paired by team pair.

**Rule.** The better of MIX and R11 against R55, 97.5% intervals for each (two comparisons):
- PASS if its lower bound is above 0; FAIL if both upper bounds are below +1; otherwise OPEN.

**Foul Play** (FPMIX): MIX on the teams of FPDEEP (seed 8274960, 504 pairs, 200k iterations, same client), paired with D8F. No claim of its own below 3 points, as the interval will be about +-3.5.

**Online**: MIX replaces D8F if it passes here and FPMIX minus FPDEEP is at least -1.5 (the estimate; tightened on 2026-12-16 at 05:17Z after Codex's review, before
any game of FPMIX; before: only an upper bound above 0). FPMIX counts only with all iteration counts right and at least 98% of the pairs. After that the live games are a randomised comparison if the bot can alternate
between the two settings by battle.

**Note, 2026-12-16 05:36Z, before any game of FPMIX.** FPDEEP ended with 436 of 504 pairs: three Foul Play instances stopped answering. It is below its registered minimum of 480, so it has NO VERDICT; its numbers on
those 436 teams: D8F 64.79, minus the one-turn search -1.15 [-4.92, 2.63], minus raw +3.56 [-0.46, 7.57]. The gain against our own network does not show against Foul Play, as the table above would predict. D8F therefore
does NOT go online, although the letter of its rule (upper bound not below 0) would allow it. FPMIX is compared with D8F on the 436 common teams and, the more important comparison, with the
one-turn search on all 504. MIX goes online only if it passes PERSONA and its estimate against the one-turn search on Foul Play is at least 0. The client now plays missing games in further rounds.
