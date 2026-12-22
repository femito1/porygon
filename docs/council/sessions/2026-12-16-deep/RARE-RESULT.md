# RARE: lessons about moves the network dismisses (2026-12-20). PASS by the rule, larger than the luck between blind networks; a repeat training is still missing

Rule: `scripts/netv2_rare/PREREG.md`. Two copies of the main gen 9 run trained 64 million decisions each from the same checkpoint. One also got 206,330 lessons: "this move you almost never play was better (or worse) than your usual one".
Each then played the human-trained network P4, which neither had trained against: 20,000 pairs of games, the same teams for both.

| | score against P4 |
|---|---|
| with lessons | 75.52 |
| without | 73.17 |
| **difference** | **+2.35 [+1.79, +2.91]** |

The rule asked for a lower bound above 0 and at least +1: **PASS**. I recomputed it from the raw games with separate code: same numbers, same teams in both arms, 0 and 1 void games, and every one of the 10 blocks of 2,000 pairs is positive (+1.38 to +3.48).

**Second opponent (diagnostic, no rule).** Against P3, another human-trained network: 75.86 with lessons, 72.17 without, **+3.69 [+2.44, +4.93]**, 4,000 pairs. Both copies had P3 among their training opponents, and P3 and P4 are relatives.
It shows that the gain is not peculiar to P4. It says nothing about training luck, because the two copies are the same ones.

## Why I do not act on it yet

**The network did not learn the lessons in general.** On lessons it was not trained on, agreement with the lesson stayed at 0.00 to 0.04; on the training lessons it reached 0.04 to 0.13. (0 is chance, 1 is full agreement.)
It did become a little more willing to play such moves at all: their average probability on held-out positions went from 0.3% to 0.9%.

So two explanations are open: the greater willingness itself helps, or this training run was simply luckier than the other. The interval above does not cover that luck, because there is only one run of each kind.

**The check.** Six snapshots of the main run, which never saw a lesson, play the same games against P4. The gain stands only if it is larger than the spread between such networks. Rule fixed before any of these games: `scripts/netv2_rare/DRIFT-PREREG.md`.

**If it stands:** the search is tested with this network against Foul Play, as the rule says, and the training is repeated with another seed. P4 is one opponent; only that shows whether the gain carries over.

## The check for training luck: STANDS (scored 2026-12-20 04:23Z)

20,000 pairs against P4 for each network, the same teams. "Blind" means: never saw a lesson.

| network | score against P4 |
|---|---|
| **with lessons** | **75.52** |
| blind: the fork without lessons | 73.17 |
| blind: the common start, 5.385B | 73.81 |
| blind: main run at 5.405B | 73.86 |
| blind: main run at 5.420B | 73.98 |
| blind: main run at 5.435B | 73.17 |
| blind: main run at 5.450B | 73.65 |
| blind: main run at 5.465B | 72.72 |

The seven blind networks average 73.48 with a standard deviation of 0.47. The rule asked for more than 74.70 (mean + 2.62 sd) and at least +1 over the mean. The network with lessons is **+2.04** over the mean: **STANDS**.
Directly against the fork without lessons it scores **52.56 [52.11, 53.01]** (20,000 pairs, no rule). I recounted all of it from the raw games with separate code: same numbers, 1 void game in all.

**The honest size is about +2, not +2.35**: the fork without lessons was a little below the average blind network.

**What is still open.** There is still only one training run with lessons, and six of the seven blind networks come from one other run, so their spread may be too small. The lessons held out of training were still not learnt, so *why* it helps is not known.
P4 is one opponent, and these are raw networks: with search, as the live bot plays, the gain can be smaller. Next: the same training with another seed, and the search test of the primary rule.

## The repeat with another seed: REPEATED (scored 2026-12-22 16:04Z)

Rule fixed before its first training step: `scripts/netv2_rare/REPEAT-PREREG.md`. The same training with lessons again, seed 9121802 instead of 9121801, on an A16 (job 1582534, parrot). It ended cleanly at 5,449,021,707 steps (sha 48127d8ddb0c0980), with no guard trip and without using its one allowed resume; the only earlier start crashed at 0.3% and was restarted from S, as recorded in the rule.
The games are the primary test's: 20,000 pairs against P4, seed 121820, the same teams. Played by `scripts/netv2_rare/repeat_eval.sh` and scored once by `repeat_score.py`, which checks every pair and that the teams are the primary test's.

| network | score against P4 |
|---|---|
| **with lessons, second run** | **75.47 ± 0.40** |
| with lessons, first run | 75.52 |
| the seven blind networks (mean) | 73.48 (sd 0.47) |

0 void games of 40,000. The rule asked for more than 74.70 and at least +1 over the blind mean: the second run is **+1.99** over it, **REPEATED**.
Reported, no rule: the second run minus the first, pair by pair, is −0.04 ± 0.56; the mean of the two runs is +2.02 over the blind mean; directly against the first run the second scores 50.24 ± 0.45 (20,000 pairs, seed 121823, 0 void). Two training runs with different seeds land at the same strength.

**What this means.** Lessons about moves the network dismisses make raw networks of this recipe stronger against P4, by about 2 points, and the gain is not one lucky run. It does not say that the bot with search gets better: that is the search test (`scripts/netv2_rare/SEARCH-PREREG.md`, running on dove04), and it alone decides what goes online.
**Still open.** P4 is one opponent. The seven blind networks share most of their history, so 74.70 is a working threshold, not an exact probability. The held-out lessons of the second run have not been measured yet, so *why* it helps is still not known.
