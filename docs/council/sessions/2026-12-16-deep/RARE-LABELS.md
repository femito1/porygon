# The labels of the RARE fork: what they say before any training result

Written 2026-12-18 ~20:20Z, with the fork running and no result of it seen. Design and rules: `scripts/netv2_rare/PREREG.md`. A label is the difference, over paired playouts to the end of the game,
between one move that the network gives less than 1% and the network's own move, in points per 100 games. Intervals are 95%.

**All labels** (217,531 roots, frozen 18:00Z): mean -3.49 +- 0.10; 27.8% above 0, 33.1% equal to 0, 39.1% below. So most dismissed moves are rightly dismissed.

**Comparator (registered, no rule).** Does the critic's choice of the rare move buy anything over a uniform choice? On the 1,500 roots that both runs kept: critic -3.71 +- 1.12, uniform -8.98 +- 1.16, difference **+5.27 +- 1.04**.
The two picked the same move in 334 roots.

**Is there something to learn? (post hoc, no rule; 217,521 roots)**
- About a third of the labels' variance (0.326) is difference between positions, the rest is playout noise. The true spread between positions is about 13 points.
- Where the critic itself puts the rare move above the network's move:

| the critic's lead | roots | mean label |
|---|---|---|
| over 0.10 | 14,362 | +1.82 +- 0.43 |
| over 0.15 | 6,280 | +4.02 +- 0.69 |
| over 0.20 | 3,100 | +5.72 +- 1.03 |

- A fit on a few simple numbers alone explains 13% of that true variance on held-out roots. Where it predicts more than 2 points: +4.06 +- 1.08 (2,061 of 54,345).

**What this does not show.** That the network learns it, or that a network that learns it wins more games. The labels are from our network against itself. The thresholds were chosen after seeing the labels.
