# What limits the rare-move lessons: results of KTUNE (step 3) and CAUSE

Read 2026-12-19 23:35Z by the rules fixed in KTUNE-PREREG.md and CAUSE-PREREG.md. Points per 100 games; [95% intervals]. Codex's check: pending.

## K = 8 pairs a label was never tuned. Was it wrong?

Cost of a position / cost of a pair: 16.7. Model: best K 14 to 15 [11, 21], about 8% of the budget wasted at K = 8; registered verdict OPEN.
Direct test (step 3), 161,588 training positions with 16 pairs, 12 draws, K = 16 on 0.755 N against K = 8 on N (equal cost). Check first: old and new pairs correlate at 0.322 (about 0.33 expected).

| N | share of the true variance, K = 8 | K = 16 at equal cost minus K = 8 | top 5%, K = 8 | K = 16 at equal cost minus K = 8 |
|---|---|---|---|---|
| 40,397 | 3.33 | +0.05 [-0.34, +0.34] | -0.31 [-0.84, +0.34] | +0.18 [-0.43, +0.74] |
| 80,794 | 4.27 | +0.08 [-0.23, +0.40] | -0.12 [-0.72, +0.40] | -0.19 [-0.84, +0.39] |
| 161,588 | 5.37 | +0.11 [-0.19, +0.41] | +0.12 [-0.39, +0.63] | +0.11 [-0.45, +0.60] |

By the rule: no difference was measured, so 14 to 15 stays an estimate of the model. No K makes the top 5% differ from zero: K is not what holds these lessons back.

## CAUSE, test B: 16,383 positions, three opponents, true battle and sampled worlds

24 refused; 1 left out because it has 6 old pairs instead of 8 (`lessons.py` left it out too; the first two runs of `cause_fit.py` stopped on it before printing a number).

| line of the plan | result | reading |
|---|---|---|
| opponent agreement | 0.681 [0.630, 0.735] | OPEN (main cause needs the upper bound below 0.70) |
| knowable share if calibrated (calibration 1.04 [0.94, 1.16]) | 0.552 [0.509, 0.598] | hidden team is not shown to be a main cause |
| knowable share, squared correlation | 0.573 [0.496, 0.661] | OPEN (needs a lower bound above 0.50) |
| ceiling / linear guess, a decision | 1.43 [1.30, 1.57] / 0.46 [0.35, 0.53] | there is something to win: not closed on this line |
| critic after 2 turns in sampled worlds, correlation; network's share of the agreed part | 0.518 [0.491, 0.546]; 0.143 [0.117, 0.168] | OPEN (first half holds, the second needs an upper bound below 0.16) |
| top tenth of the search lead | against S +0.95 [0.19, 1.60], P4 -2.93 [-3.57, -2.33], G9s -2.42 [-3.16, -1.72]; T_P4 - T_S/2 -3.41 [-4.08, -2.75], T_G9s - T_S/2 -2.90 [-3.58, -2.11] | HOLDS: the search's favourites are good mainly against ourselves |

The one line that decides: the search promised +14.1 for these moves; they bring +1.0 against our own network and lose 2 to 3 against two others. Taking every dismissed move that the search prefers loses 0.88 [0.75, 1.02] a decision over the three opponents;
preferring by the critic after 2 turns, over the three opponents, wins 0.35 [0.25, 0.45].

Test A: no lesson made from every searched move beats the old one at the top 5% (all minus delta -0.46 [-1.16, +0.48]).

**Cure by the plan:** labels and the search's playouts against several networks. It must pass its own offline test on new games before any training.
**Not shown:** that this gains games; P4 and G9s are two outsiders, neither is Foul Play or an arena bot.
