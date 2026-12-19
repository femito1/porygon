# CAUSE: where the lost signal of the rare-move lessons goes, and which cure follows

Written 2026-12-19 ~19:00Z, before either test below has run. Everything in points per 100 games unless said otherwise. Delta = result after a dismissed move a minus result after the network's own move b.

**The problem.** From the position alone the network explains 5 to 6% of the true spread of Delta (SD 13 to 17), and the 5% of moves it likes best are truly worth about 0. More pairs a label (KTUNE) and more lessons (curve.py) raise the share, not the top.

**Already seen, so not evidence here (exploratory, 3,198 positions with a uniformly drawn rare move, `scripts` of 18:40Z):** in the TRUE battle S's critic after ONE turn (4 tries) correlates 0.60 [0.54, 0.66] with the true Delta,
slope 0.91, no bias, and its favourite 5% are truly worth +5.7 [2.0, 9.6]; after two turns 0.71 and +7.9 [4.2, 12.6]. So S can judge the position after the move. DISTILL2 (210,637 positions, full search scores): 3.2% of the gap closed on new positions.

Five places the signal can go, each with another cure:

| | cause | cure if it is large |
|---|---|---|
| 1 | hidden team: the label is played in the true battle, whose hidden part the network cannot see | one pair in each of many sampled worlds (same price) |
| 2 | opponent: the move is good against our own network only | labels, and the search's playouts, against several networks |
| 3 | noise of the playouts | KTUNE; or the critic's view after a few turns as the lesson |
| 4 | foresight: knowable and general, but only visible after the move | do not teach the policy from the position; hand it, or the search, what follows the move |
| 5 | nothing to win | close the idea |

## Test A, "every move searched is a lesson" (causes 3 and 4; stored data only)

The label generator searched EVERY dismissed move at each position (7 on average, 16 sampled worlds, 4 turns, S's critic) and we kept the lesson of one. Same network part (last block and new head), same training, validation and test games as `learn.py`.
Arms, two seeds each: `delta` (as before) · `one` (Delta, and the search score of a) · `all` (Delta, and the search score of every dismissed move) · `all4` (the same with a quarter of the games).
Loss: 0.07 x (h(a) - h(b) - Delta)^2 (0.07 = squared ratio of the two errors, about 0.05 for a search score and 0.19 for Delta), plus the mean over the searched moves x of (h(x) - (q(x) - v))^2. h(x) stands for the worth of x minus v, so both terms ask for the same thing. The epoch is chosen on the validation games by the squared error on Delta, the same for every arm. Judged once on the test games by h(a) - h(b) against the true Delta.

- **Noise was the problem**: `all` has a true top 5% of at least +2 with a lower bound above 0 and beats `delta` (paired, lower bound above 0), both seeds averaged. `all` against `one` tells whether it is their number. Cure: dense search lessons; next a fork plan.
- **Foresight**: the upper bound of the top 5% of `all` is below +2, while the search's own lead picks clearly more on the same games. Low-noise lessons do not repair it, so the network cannot foresee at this size of data.
- Otherwise OPEN. `all` against `all4` tells whether more of them would still help; it changes no verdict.

## Test B, the same two moves judged six ways (causes 1, 2, 4, 5; new playouts)

Stored TEST positions, `roots.py --more --foes P4 G9s`. To the end of the game, we are S throughout, temperature 1. Opponent S, P4 (learned from human games) or G9s (trained from scratch), in the TRUE battle (T) or in sampled worlds as our search draws them (W); 8 pairs in each of the six cells,
no world or dice shared between cells. Positions: all of the tenth with the highest search lead q(a) - v, and a random part of the rest, weighted back.

Estimates, all from covariances between cells that share no luck; intervals by bootstrap over positions (one per game):
- true variance in cell T_o: between its halves. **Opponent agreement** = mean over o != o' of cov(T_o, T_o') / sqrt(var T_o var T_o').
- **Knowable share** = cov(W_o, T_o) / var T_o, summed over o, if the sampled worlds are calibrated (cov(W, T) / var W = 1); without that assumption only the squared correlation counts, and as a lower bound.
  It speaks of what the public history allows; the network sees a little less than that.
- **General and knowable** K2 = mean over o != o' of cov(W_o, T_o').
- **Ceiling**: what somebody who knew the general, knowable part exactly would win at such a decision: E[max(0, N(mean T, K2))], a normal assumed.
- **Won by a linear guess**: take a where a linear fit of the mean T on the W cells (results, S's critic) and the search lead is above 0; fitted on one half of the positions, judged on the other, one gate for all three opponents. A real lower bound of the ceiling. The same for the plain gates "critic after t turns in W above 0" and "search lead above 0".
  (Changed before any data: the first version took a wherever the mean of 16 pairs was above 0 and would have closed the idea on it. On made-up data with 1.77 to win that rule wins 0.10, so it says nothing about the ceiling.)
- **Foresight curve**: correlation of S's critic after 1, 2, 4, 8 turns in the W cells with T.
- **FREE's picks**: mean T_S, T_P4, T_G9s in the top tenth of the search lead.
- **A bad b can make all opponents agree**: agreement again where b has 70% or more, the covariances of a and of b by themselves, and b minus v in the top tenth.
- The network's prediction (arm `delta`) and the search lead: their share of the part on which all opponents agree.

Reading (95% intervals; each line by itself):

| line | says |
|---|---|
| opponent agreement: upper bound below 0.7 / lower bound above 0.85 | opponent is a main cause / is not |
| knowable share if calibrated: upper bound below 0.4, and cov(W,T)/var W holds 1 | hidden team is a main cause |
| knowable share, squared correlation: lower bound above 0.5 | hidden team is not a main cause |
| ceiling and linear guess: both upper bounds below 0.2 a decision (a threshold by judgement) | close the idea |
| S's critic after 2 turns in W: correlation with T at least 0.4 (lower bound), and the network's share of what the opponents agree on below 0.16 = 0.4 squared (upper bound) | foresight is a main cause |
| top tenth: T_S above 0 and T_P4 - T_S/2 or T_G9s - T_S/2 has an upper bound below 0 (97.5% each) | the search's favourites are good mainly against ourselves |

Anything between the two bounds of a line is OPEN for that line. More than one cause can hold. The cure is the one of the largest cause; it must then pass its own offline test, on games not used here, before any training.

**Precision worked out beforehand.** Var of one pair about 2,800, so 350 for a cell mean; true variance about 170. With 16,000 positions the error of one covariance is about sqrt(520 x 520 / 16,000) = 4, that is 0.024 of 170. The top tenth (4,300 positions): standard error 0.35, so +-0.7 for each mean. The bootstrap draws whole positions inside the two strata.
**Not answered.** Foul Play and people are other opponents again; P4 and G9s are only two outsiders, and we play S in all cells. Foul Play is not used, here or later, to choose anything.

**Codex's review before any run (2026-12-19 18:45Z), checked by me.** Taken over: the share without the calibration assumption is a squared correlation; one gate for all opponents and no closing on a noisy gate; a shared bad b; paired arms and one validation criterion in test A; +-0.35 was one standard error; strata in the bootstrap; an absolute bar for foresight;
the test of the opponent numbering. Not taken over: "the two losses ask for different things" (both are worth minus v); counts per opponent (the analysis already asks for 4 of 8 in every cell). His guesses: agreement 0.82, knowable 0.45, top 5% of `all` +1.0.
Mine: 0.75, 0.6, +0.5; foresight the largest cause.
