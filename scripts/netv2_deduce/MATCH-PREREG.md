# DEDUCE: the match. Registration

Written 2027-01-01 after the held-out measurement (`RESULT.md`: PASS), before any timing and before any game; fixed by the commit that adds this file. The idea, the size and the rule are Codex astra's (`docs/council/astra-20261227/DECISION-9.md`, section 4). They are the numbers of COUNTER (`../netv2_counter/PREREG.md`).

## Question

With DEDUCE the sets that the search draws for the opponent's Pokemon are closer to the real ones (loss -11.1% [10.4, 11.8]). Does the bot win more with them, for the same thinking time? A search that is told the real moves wins 2.58 [1.27, 3.90] points more; that is the most there is to gain, and honest guesses get a part of it at best. Better guesses are no proof: INFORMED predicted better too and lost 2.95 points.

## What is played

- Network: the live one, SIGHT (`7969697382c42b9d`), the same file in both arms.
- Without the option: the live search (depth 8, mean, opponents' replies mixed, 64 worlds). With it: the same search, the sets of the seen opposing Pokemon drawn by `evidence.js`. The program is the one of the held-out games, checked by its checksums (`FROZEN.txt`), with this match's lists and scorer.
- Opponents: P3 and G9P4, each with a search of depth 4, equally weighted.
- Worlds with the option: the largest even number, up to 64, for which the mean thinking time on the 200 recorded requests of the arena is not longer than without it (`../netv2_size/time_worlds.py ... deduce`, as for COUNTER), measured once on an idle T4 before the first game of that arm. With fewer than 60 there is no match: the rules have to become faster first.
- 10 duplicate pairs a shard, the same teams for both arms and both seats. Seeds 8471000 to 8471399 (P3) and 8471500 to 8471899 (G9P4), used nowhere before. The lists of both stages are fixed by this commit, before the timing.
- Before the smoke games: two finished shards of MOVES' usual search are played again on a T4 without the option. Every record has to be the same. (On the A40 the same was done with the held-out measurement.)

## Rule

D: with the option minus without, in points of winning chance; the paired difference of each duplicate pair, the mean of the two opponents' means; SE from the variance of the pairs within each opponent.

**Look, after 3,200 pairs an arm** (1,600 against each opponent; shards 0 to 159):

- D <= 0: CLOSED FOR BUDGET. This says nothing about whether it works.
- D > 0: on to 8,000. The look cannot say yes.

**Final, 8,000 pairs an arm** (4,000 against each opponent, the first 3,200 included), in this order:

1. ADVANCE if D - 1.645 SE > 0 and neither opponent's estimate is below -0.5.
2. CLOSED if D + 1.96 SE < 1.
3. UNDECIDED otherwise. No more games for this configuration.

The ordinary two-sided 95% interval is reported next to every decision. ADVANCE earns the check for harm against Foul Play (504 pairs an arm at 200,000 iterations, not below -2.5; `../netv2_harm`, check `DEDUCE`) and, if that is passed, a registered randomised trial in the arena. It does not put the option online by itself.

Nobody looks at a score between the two points. The scorer refuses while a shard is missing, when an arm was not played with its own setting, and when both arms gave the same scores everywhere. A shard with an error is played again whole; a shard that keeps failing stops the test instead of being left out.

Astra expects 0 to +1 point. With COUNTER's variance the chance of ADVANCE is about 36% for a true gain of +0.5 and 83% for +1.0, and 4.7% for none.

## Where

`match.sh all` on one T4 that is idle during the timing; `match.sh help` on any other card that trains nothing (T4s, the A40 of NOAUX' job). The helpers start with the usual search's first 320 shards, which are needed whatever the timing says, so that no card waits for it. The results stay in the home folder (`~/porygon-runs/deduce-match`). 56 to 76 T4-hours.

## Changes and checks after the registration, before the first game with the option

**2027-01-01, 22:00Z, after Codex astra's reading** (`docs/council/astra-20261227/DECISION-10.md`). Nothing about the question, the games, the program of the match or the rule changes.

- **A mistake in the cache of battles** (`evidence.js`, `follow`): it compared only the first and the last message it had read. Online, two battles against the same opponent can share both, and the second would go on with the first one's story. In the match every game has a number of its own, so it cannot happen there, and the match keeps its program. The repaired file (every message is compared) is what goes to Foul Play and to the arena; before that it plays two of the match's smoke shards again and has to give the same records.
- The timing requests were searched for such a mix-up: 200 requests from 154 battles, no two battles share the key, 865 reuses, none wrong. The timing stands.
- Which machine played which shard is written down (`run/PLAYED`), so that the arms' share of T4 and A40 can be reported.
- After ADVANCE everything up to the arena is ready: `../netv2_harm/PREREG.md` (section DEDUCE), `../pkmnbot/TRIAL4-PREREG.md` (section DEDUCE).
