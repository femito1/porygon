# The Tera counterpart in the search: registration

Written 2026-12-27, before any timing and before any game; fixed by the commit that adds this file. The idea, the size and the rule are Codex astra's (docs/council/astra-20261227/DECISION.md, section 3, and its answer of the same evening, which replaces the 3,000 pairs written there: "My original 3,000 was too small for the improvement we're looking for").

## Question

The search only looks at moves to which the network gives at least 1%. When the network has a favourite attack, the same attack with Terastallizing (or without it, if the favourite is the Tera version) is often below that and is never looked at. Does the bot win more if that one move is always looked at too, for the same thinking time?

## The option (`--counter`, deep.py `counterpart`, deepplayer.py `counter`)

The network's favourite over all legal actions is a move: its other version (action + 16 or - 16) joins the searched moves if it is legal and has less than 1%. It pays the price of a prior of 1% (tau 0.01 x log 0.01). The decision stays what it would have been unless the added move beats it. Where only one action has 1% or more, the bot skips the search today; with the option it searches the two, and the sampled choice stands unless the added move beats the favourite. Nothing else changes. No threshold is tried.

Why it is worth a test, and no more than that (exploratory, 999 recorded games, 2,972 positions): 38 choices changed, +7.50 [5.27, 10.28] points of simulated winning probability where they did, +0.096 per decision, 50.8% more branches. The simulations share the opponents and the value network with the search itself. A broader form of the idea, searching every move, gained 4.75 against P3 and lost 3.77 against Foul Play.

## What is played

- Network: the one that TRIAL 3 leaves online, the same file in both arms.
- Both arms: the live search (depth 8, mean, opponents' replies mixed, 64 worlds without the option), against P3 and against G9P4 with a search of depth 4, as in netv2_twin.
- With the option: the number of worlds for which the mean thinking time on the 200 recorded requests of the arena is not longer than without it (`time_worlds.py ... counter`, the rule of netv2_size), measured once, on an idle card, before the first game.
- 10 duplicate pairs a shard, the same teams for both arms, seeds 8296000 to 8296399 (P3) and 8296500 to 8296899 (G9P4), used nowhere before. Both stages' lists are fixed before the timing.
- Before that: two finished shards of SIGHT's test are played again with this program and the option off. Every record has to be the same. If not, nothing is played.

## Rule

D: with the option minus without, in points of winning chance; the paired difference of each duplicate pair, the mean of the two opponents' means; SE from the variance of the pairs within each opponent (netv2_twin's estimate).

**Look, after 3,200 pairs an arm** (1,600 against each opponent; shards 0 to 159):

- D <= 0: CLOSED FOR BUDGET. This says nothing about whether it works.
- D > 0: on to 8,000. The look cannot say yes.

**Final, 8,000 pairs an arm** (4,000 against each opponent, the first 3,200 included), in this order:

1. ADVANCE if D - 1.645 SE > 0 and neither opponent's estimate is below -0.5.
2. CLOSED if D + 1.96 SE < 1.
3. UNDECIDED otherwise. No more games for this configuration.

ADVANCE earns the check for harm against Foul Play (504 pairs an arm at 200,000 iterations, as registered in netv2_sight/SEARCH-PREREG.md, "Added 2026-12-24") and, if that is passed, a randomised trial in the arena. It does not put the option online by itself. The ordinary two-sided 95% interval is reported next to every decision.

Nobody looks at a score between the two points. The scorer refuses while a shard is missing. A shard with an error is played again whole; a shard that keeps failing stops the test instead of being left out.

## What the rule can do (Codex's estimate from netv2_twin's variance, normal approximation)

| True gain against both | Chance of ADVANCE | T4-hours expected |
|---|---:|---:|
| 0 | 4.7% | 39 |
| +0.5 | 36% | 49 |
| +1.0 | 83% | 54 |
| +1.5 | 99% | 56 |

+2 against one opponent and 0 against the other: 75%. If the variance is SIGHT's and not TWIN's, the chance at +1.0 is about 62%.

## Where

dove01 (job 1600804) after SIZE's rehearsal; dove02 helps from the end of the lists when its reference games are done (`run.sh help`). At most 56 T4-hours. No training machine is used.

## Changes before any timing and any game

**2026-12-27, 21:45Z, after Codex's check of the program** (its words: "keep the registered experiment and statistical rule"; nothing about the question, the games or the rule changes):

- The match program crashed when the added move lost and the choice made without a search was a move that had not been searched. It now logs the number of worlds from the searched moves; a test plays that case.
- A search that hangs during the timing is measured again, on both sides, and its time does not count. Before, hangs of the bot without the option could have given the option more thinking time.
- The check "nothing changes with the option off" uses the finished shards of the network that is tested, not always those of LIVE.
- A machine shows a sign of life every minute. The shards that a dead machine had taken are free after 20 minutes. Only one main driver runs, whatever the machine.
- A result that cannot be written is written again; a result without a known decision stops the test.
- 22:05Z: the test is kept in the home folder of the cluster (`~/porygon-runs/counter`), because the shared disk is full again and again. It only reads from the shared disk.
