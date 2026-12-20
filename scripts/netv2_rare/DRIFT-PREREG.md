# Is RARE's +2.35 more than the luck of a training run? (fixed 2026-12-20, after the primary result, before any of these games)

The primary test passed: rare 75.52, control 73.17 against P4, +2.35 [+1.79, +2.91]. Its interval covers luck in games and teams, not luck in training: there is one run per arm.
A reason for doubt: the lessons held out of training are not learnt (agreement 0.00 to 0.04, against 0.04 to 0.13 on the training rows), so it is not clear what made the network better.

**Games.** Six snapshots of the main run G9q, which never saw a lesson and continued from the same S: S itself (5.385B) and the first checkpoints at or above 5.405B, 5.420B, 5.435B, 5.450B and 5.465B, each against P4
with the code, pairs, teams and seed of the primary test (20,000 duplicate pairs, seed 121820). With the control arm that makes 7 blind networks. Scored once, when all are complete (`drift.sh`, `drift_score.py`).

**Rule.** m and s are the mean and standard deviation of the 7 blind scores. The gain STANDS if rare > m + 2.62 s (97.5% prediction bound for one more blind network, t with 6 degrees of freedom) and rare - m >= +1.
Otherwise it is WITHIN DRIFT, and the PASS of the primary test is not acted on before the fork has been repeated with another seed.

**Limit.** Six of the seven come from one run, so neighbours resemble each other and s may be too small. STANDS is therefore not proof either; it only justifies the search test of the primary rule and a repeat with another seed.

**Also played, no rule:** rare against control directly, 20,000 pairs, seed 121822.
