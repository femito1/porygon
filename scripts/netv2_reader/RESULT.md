# READER (2026-12-20, exploratory): a trained reader of the imagined games is at best slightly better than a threshold on their average

Question: our search averages its imagined games. Does a small trained model that reads them (each turn, each simulated opponent, spread, risk) choose better, against an opponent that was neither imagined nor trained on?

Data: the 16,383 decisions of CAUSE (a dismissed move against the network's move), 8 imagined games per opponent, true results against S, P4 and G9s. `pack.py` condenses them, `reader.py` trains and judges. Two opponents are imagined and trained on, the third judges. Five folds by seed; intervals resample seeds. Points per decision over never playing the dismissed move.

| imagined + trained / judge | average after turn 2 | fitted threshold on it | reader (ridge) | reader (small net) | ridge minus threshold | net minus threshold |
|---|---|---|---|---|---|---|
| S+P4 / G9s | +0.15 | +0.19 | +0.29 | +0.28 | +0.11 [-0.00, +0.22] | +0.10 [-0.03, +0.22] |
| S+G9s / P4 | -0.07 | +0.06 | +0.06 | +0.04 | -0.00 [-0.09, +0.08] | -0.01 [-0.09, +0.06] |
| P4+G9s / S | +0.43 | +0.38 | +0.44 | +0.43 | +0.07 [-0.04, +0.20] | +0.06 [-0.06, +0.20] |

- No interval on an unseen opponent excludes zero. Not worth a live change. A later version would need far more true results; here each rests on 8 paired battles per opponent.
- Side remark: with these 16 imagined games, reading them after turn 8 or 12 was worse than after turn 2 (judged on the unseen opponent -0.31, -0.36, +0.04 at turn 8). Later turns carry more luck, and 16 games do not average it away. The live bot uses 64, and these are only rare moves: no ground to change its depth.

Limits: the positions had been looked at before, only rare moves, three related tables, networks of one family, no registered rule.
