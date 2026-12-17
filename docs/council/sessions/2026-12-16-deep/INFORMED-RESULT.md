# INFORMED: guessing the opponent's team better makes our search weaker (2026-12-17). CLOSED

Rule: `scripts/netv2_ledger/INFORMED-PREREG.md`. 1,000 seat-swapped pairs per arm against the human-trained P3 with a 4-turn search, all complete, no errors.

| our search | score | minus MIX (97.5%) |
|---|---|---|
| MIX: unseen Pokemon taken from other random teams | 62.70 [60.78, 64.62] | |
| EXACT: teams finished by Showdown's own generator | 60.75 [58.80, 62.70] | -1.95 [-4.25, +0.35] |
| INFORMED: EXACT, and each team weighed by the opponent's past orders | 59.75 [57.74, 61.76] | **-2.95 [-5.41, -0.49]** |

- INFORMED is worse than MIX. INFORMED minus EXACT is -1.00 [-2.73, +0.73]: the upper bound is below +1, so by the rule the past choices are closed for the search.
- EXACT did not pass. By the letter of the rule it may still replace MIX, since its upper bound is above 0. I do not use that: the reason given was "a correction at no cost", and the estimate is a cost of 2 points. MIX stays.
- Both corrections had predicted the hidden teams better offline (EVIDENCE: GO; the bench 1 to 6% better). Better guesses about the hidden team are therefore not enough for better play in this search.

**Why is open.** Possible, none tested: the weighing leaves fewer effective worlds (about two thirds of them, by the logged shares), so the means are noisier; the simulated opponent knows its own team while our critic was trained on
what is visible; or a fault in the new code that the offline checks do not see. The machines failed at 08:53Z after 223 of 250 shards; the rest was played from 16:11Z with the same code and seeds.
