# RARE: lessons about moves the network dismisses (2026-12-20). PASS by the rule, cause not shown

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
