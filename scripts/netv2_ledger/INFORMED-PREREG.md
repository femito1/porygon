# INFORMED: a search that guesses the opponent's team with all it knows

Written 2026-12-16 18:30Z, before any game. Two hidden assumptions about the opponent's team, both found wrong offline:
1. **Its unseen Pokemon can be anything.** We fill the team with Pokemon of other random teams. 23 to 36% of the teams drawn so (1 to 5 seen) break Showdown's rules and cannot exist. `--exact` lets Showdown's own
   generator finish the team around the seen Pokemon: 0.0 to 0.1%. The bench is predicted 1 to 6% better (`scripts/netv2_bench/check.js`, 1,500 generated teams).
2. **Its past choices say nothing.** `--trust 0.5` weighs each drawn team by how well it explains the orders so far (`scripts/netv2_evidence`).

**Arms**, all the search MIX of PERSONA against the same opponent (P3 with its 4-turn search, unchanged), the same 1,000 seat-swapped pairs (seeds 8268600 + shard):
- MIX: the finished arm, not played again. - EXACT: with 1. - INFORMED: with 1 and 2.
INFORMED is played only if the registered test of EVIDENCE gives GO; otherwise only EXACT.

**Rule**, paired differences to MIX, 97.5% intervals (95% if only EXACT is played), at least 98% of the pairs, no errors:
- an arm with its lower bound above 0 PASSES (the better one, if both): it plays Foul Play (504 pairs) and goes into the arena trial if its estimate there against MIX is at least 0 and it fits the 45 s clock.
- EXACT is a correction of a wrong model at no cost. It replaces MIX in later tests also without a pass, unless its upper bound is below 0.
- INFORMED minus EXACT (95%) is the worth of the past choices: upper bound below +1 closes them for the search.
- otherwise OPEN.
Known limits: after Trick, Trace or a disguise the replay of earlier requests is not exact. All teams of a decision share that error, so it blurs the weights rather than favouring one team.
