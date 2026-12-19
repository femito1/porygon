# What limits the rare-move lessons: results of KTUNE (step 3) and CAUSE

Read 2026-12-19 23:35Z by the rules fixed in KTUNE-PREREG.md and CAUSE-PREREG.md. Points per 100 games; [95% intervals]. Codex's check: done 2026-12-19 (audit R78); its corrections are in this version.

## K = 8 pairs a label was never tuned. Was it wrong?

Cost of a position / cost of a pair: 16.7. Model: best K 14 to 15 [11, 21], about 8% of the budget wasted at K = 8; registered verdict OPEN.
Direct test (step 3), 161,588 training positions with 16 pairs, 12 draws, K = 16 on 0.755 N against K = 8 on N (equal cost). Check first: old and new pairs correlate at 0.322 (about 0.33 expected).

| N | share of the true variance, K = 8 | K = 16 at equal cost minus K = 8 | top 5%, K = 8 | K = 16 at equal cost minus K = 8 |
|---|---|---|---|---|
| 40,397 | 3.33 | +0.05 [-0.34, +0.34] | -0.31 [-0.84, +0.34] | +0.18 [-0.43, +0.74] |
| 80,794 | 4.27 | +0.08 [-0.23, +0.40] | -0.12 [-0.72, +0.40] | -0.19 [-0.84, +0.39] |
| 161,588 | 5.37 | +0.11 [-0.19, +0.41] | +0.12 [-0.39, +0.63] | +0.11 [-0.45, +0.60] |

By the rule: no difference was measured, so 14 to 15 stays an estimate of the model and K stays OPEN. At equal cost no advantage of 16 pairs was detected. On the same positions (16 pairs against 8, so more computing) the share of the variance rises by +0.42 [0.16, 0.70], the top 5% by +0.05 [-0.40, 0.52]: doubling K did not rescue the top 5% for this learner.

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

The line that decides, for the top tenth of the search lead (a = the dismissed move, b = the network's move, v = the critic's value of the position):

| judged against | a - v | b - v | a - b |
|---|---|---|---|
| S (our own network) | +8.62 | +7.66 | +0.95 |
| P4 | +23.00 | +25.93 | -2.93 |
| G9s | +17.21 | +19.63 | -2.42 |

The search lead is q(a) - v, so its promise of +14.1 must be compared with a - v = +8.62 against S, not with a - b (the first version of this page did that, which was unfair). Of those 8.62 points, b brings 7.66 as well. Against the two outsiders both moves win more than v says, b more than a.
Taking every dismissed move that the search prefers loses 0.88 [0.75, 1.02] a decision over the three opponents; preferring by the critic after 2 turns, over the three opponents, wins 0.35 [0.25, 0.45].

Codex rebuilt this contrast from the raw rows (T_P4 - T_S/2 [-4.15, -2.65], T_G9s - T_S/2 [-3.73, -2.06]); it also holds where the network gives b at least 95% (+0.72, -3.43, -4.05).
Limits: the moves were selected by a search against S, which is the population of interest but favours S by construction; P4 and G9s differ from S in strength and in style at once, so this does not say which of the two matters.

**Test A: its FORESIGHT rule HOLDS** (missed in the first version of this page, found by Codex). Top 5% of `all` +0.15 [-0.46, +0.96], upper bound below +2, while the search's own lead picks +3.37 [+2.33, +4.47] on the same games.
Low-noise lessons do not repair it (`all` minus `delta` -0.46 [-1.16, +0.48]): at this size of data the network cannot see from the position what the search sees by playing on. Only test B's foresight line is OPEN.
Limit: the true Delta of test A is against our own network, so by test B part of that +3.37 is itself only good against ourselves.

**Two causes hold, with two cures by the plan:** (opponent) labels and the search's playouts against several networks; (foresight) do not teach these moves to the policy from the position, leave them to the search. Together: several opponents inside the search first, not new lessons for the policy. That must pass its own offline test on new games before any training.
## Is it the mixture, or only more computing? (exploratory, `equal.py`)

The +0.35 above uses 24 sampled worlds, three times those of one opponent alone. Here every gate gets 8 worlds: play a instead of b when the critic after 2 turns prefers it. Gain a decision, same positions as test B.

| worlds from | mean of three | judged against S | P4 | G9s |
|---|---|---|---|---|
| S 8 | -0.07 [-0.19, +0.06] | +0.42 | -0.38 | -0.23 |
| P4 8 | +0.15 [+0.04, +0.25] | +0.25 | +0.03 | +0.16 |
| G9s 8 | +0.14 [+0.03, +0.25] | +0.27 | -0.19 | +0.34 |
| S 4, P4 4 | +0.07 [-0.02, +0.17] | +0.38 | -0.13 | -0.04 |
| S 4, G9s 4 | +0.11 [+0.01, +0.21] | +0.41 | -0.21 | +0.14 |
| P4 4, G9s 4 | +0.17 [+0.08, +0.26] | +0.27 | -0.03 | +0.26 |
| S 2, P4 3, G9s 3 | +0.17 [+0.08, +0.26] | +0.33 | -0.03 | +0.21 |
| all, 24 worlds | +0.35 [+0.25, +0.45] | +0.56 | +0.13 | +0.37 |

Judged only against the opponent that was not used, at equal worlds:
S 4 + P4 4 minus S 8, on G9s: **+0.19 [+0.07, +0.31]**. S 4 + G9s 4 minus S 8, on P4: **+0.18 [+0.07, +0.28]**. Cost on S itself (S 4 + P4 4 minus S 8): -0.04 [-0.16, +0.08], none measured.
Reading: mixing helps against an opponent it has not seen, at the same number of worlds; but about half of the +0.35 comes from three times the worlds. In absolute terms neither of these two mixtures gains against the unseen opponent (-0.04 and -0.21): they only lose less than S alone.
Exploratory: chosen after test B was read, on the same positions. It needs new games with the rule fixed first. The live bot (MIX) already mixes S and P4 half and half, so the open question is whether a third, different opponent adds to that.

**Not shown:** that this gains games; P4 and G9s are two outsiders, neither is Foul Play or an arena bot.
