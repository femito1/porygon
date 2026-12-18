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

## Is the fork strong enough to show anything? (2026-12-18 20:15-20:25Z, while arm `rare` trains, before any match)

`scripts/netv2_rare/kappa.py` on the frozen labels [M for the labels, E for the totals per game]. The loss stops at u = κΔ with κ = 2, about ±0.26 for a true Δ of 0.13,
while the rare moves lie at d₀ = −5.6 (median). Gain of one such decision at temperature 0.5, in points per 100 games:

| κ | Δ from half the playouts, judged on the other half | Δ from simple numbers, held out | a made-up oracle that knows every Δ |
|---|---|---|---|
| 2 (the fork) | +0.0016 | +0.0021 | +0.017 |
| 80 | +0.34 | +0.08 | +2.95 |
| 160 | +0.50 | +0.13 | +3.42 |

With about 30 such decisions a game, κ = 2 is worth about +0.06, and +0.5 for the oracle, under the +1 the rule asks for. Nobody compared κ with d₀ when it was chosen (Codex R62 proposed it, I adopted it).

The log of the arm (145 of about 1,540 updates) agrees that little is learnt: the rare loss rose from 0 to about +0.32 (PPO's own drift of these logits is several times the target),
and the held-out agreement is 0.044, where "always avoid" would have 0.17 (0.278 positive, 0.391 negative, 0.331 zero).

**Codex R72: NOT FUTILE**, checked by me. Right: the sum sees only the probability conditional on a or b; ×30 is a guess; the oracle is a scenario and no ceiling; and the lessons reach further than rare moves,
since two references b, b′ for the same a also teach the gap between b and b′ (κ·(Q(b) − Q(b′))), which can matter at 50/50 decisions. My answer: there PPO already has a full-strength signal from far more games,
and the measured agreement shows no such learning so far. So: "weak by design", not "proved futile". Stopping early would be legitimate if written down as ended after the fact, without a verdict.

## Can the network learn these lessons at all? (2026-12-18 20:19-20:40Z, while arm `rare` trains, before any match) [M]

`scripts/netv2_rare/learn.py`, `stack.py`. A fresh head on S predicts Δ directly (squared error, no κ, nothing else to learn); 161,602 rows for training, 11,015 choose the epoch, 43,429 for the test, split by game. "Share" = part of the true variance of Δ explained on the test games.
The search numbers (the candidate search's scores, 16 worlds) come from other worlds than the label, so nothing leaks from one into the other.

| What predicts Δ | share | true Δ of the 5% it likes best |
|---|---|---|
| simple numbers, no search (prior, value, turn, d₀) | 2.3% [1.8, 2.8] | +0.005 ± 0.004 |
| **the same and the search's scores** | **13.3% [11.4, 15.0]** | **+0.044 ± 0.006** |
| network, new head only | 5.6% [4.7, 6.6] | +0.003 ± 0.005 |
| network, last block and head | 6.3% [5.1, 7.4] | +0.006 ± 0.005 |
| network, everything | 6.2% [5.1, 7.2] | +0.001 ± 0.005 |
| search and network together | 14.0% [12.0, 15.7] | +0.050 ± 0.005 |

(± is one standard error.) Every network variant is best after one epoch and memorises from then on. The network adds 0.65 [0.42, 0.88] points of share to the search, so it knows almost nothing the search does not.

Reading: from the position the network can tell how bad a dismissed move is, not which dismissed moves are good. Which ones are good shows up by looking ahead. So the fork's weak κ is not its only problem: with these 160,000 lessons the raw network has little to learn from, whatever κ.
Not shown: that far more lessons would not help (`curve.py` measures how the share grows with their number), and that the limit is the network and not the noise of eight pairs a label.

### The same with fewer lessons (2026-12-18 20:32-21:09Z) [M]

`scripts/netv2_rare/curve.py`, last block and head, same validation and test games; each draw is another random part of the training games. All games = the run above (one run).

| lessons | share explained, each draw | mean | true Δ of the 5% it likes best |
|---|---|---|---|
| 10,100 | 1.7, 1.8, 1.7% | 1.7% | -0.003 to +0.001 |
| 20,200 | 2.2, 2.1, 2.6% | 2.3% | -0.003 to +0.004 |
| 40,400 | 2.3, 3.1% | 2.7% | -0.007, +0.003 |
| 80,800 | 4.4, 4.5% | 4.5% | +0.002, +0.005 |
| 161,602 | 6.3% | 6.3% | +0.006 |

(The standard error of every number in the last column is 0.005.) The rise to the last point looked suspicious after the first draw at a quarter (2.3%), so I looked for the same game on both sides of the split:
none; the 217,531 rows are 217,531 different games and no position occurs twice. The two draws at a half then fell on the line.
Reading by the rule written beforehand (audits/R74-softmax-well.md): the last doubling gives **+1.8 points**, between "go on" (+2) and "drop" (under +1). **Undecided**; not rounded up.
Limits: the schedules differ (6/sqrt(fraction) epochs, the same 100 warm-up steps), so the low end may be a little too low, and the last point is one run. More lessons teach the network more about how bad a dismissed move is;
at no size does its favourite 5% differ from zero, and that is what would win games.

## Is there a better way to choose from the search's scores? (2026-12-18, post hoc) [M]

`scripts/netv2_blind/rule.py` on the 2,972 BLIND positions, where every legal move was searched twice, 64 worlds x 8 turns: one run chooses, the other judges. Hundredths of a win per decision, against the network's top move:

| rule | gain | against FREE |
|---|---|---|
| FREE (highest score) | +0.99 [0.86, 1.11] | |
| only moves with prior of 1% or more | +0.41 [0.33, 0.48] | -0.58 [-0.69, -0.49] |
| highest score + 0.001·log prior | +1.04 [0.91, 1.16] | +0.05 [0.03, 0.07] |
| + 0.01·log prior (what MIX adds) | +0.61 [0.51, 0.72] | -0.37 [-0.44, -0.30] |
| dismissed moves must lead by 0.01 | +1.03 [0.90, 1.15] | +0.05 [0.03, 0.07] |
| best of 18 numbers, fitted on other games | +1.02 [0.90, 1.14] | +0.03 [0.00, 0.06] |

A dismissed move that leads by less than 0.01 is really worse (-0.4), by 0.02-0.04 better by 1.7, by more than 0.08 better by 10.8. But the rule as a whole has 5% to gain at most here (best of 16 settings tried, so a little less): no match for that. The noise of one mean (0.014) is small against the spread of the moves (0.068).
What is left to gain in the search is not in how it picks, but in whether its playouts are true (who the opponent is, how both sides play on).
