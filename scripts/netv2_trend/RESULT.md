# TREND: result (scored once, 2027-01-01 23:11Z)

**NO TREND SHOWN. In 647M decisions of the main training, about four days, its raw strength has not measurably grown:** slope -0.077 [-0.237, +0.084] points per 100M decisions, over the whole stretch -0.50 [-1.54, +0.54]. A gain of more than about half a point can be excluded by this interval.

16 saved networks from 6,787.5M to 7,435.0M decisions, each 3,200 pairs of games against SIGHT and 3,200 against P3, raw, the same teams for all; 102,400 pairs, all 256 shards whole at the first try, 81 minutes on the A40.

| slope, points per 100M | estimate | 95% |
|---|---:|---|
| both opponents, from the scatter of the 16 networks (the registered number) | -0.077 | [-0.237, +0.084] |
| both opponents, from resampled teams | | [-0.166, +0.020] |
| against SIGHT alone | -0.012 | [-0.212, +0.189] |
| against P3 alone | -0.141 | [-0.313, +0.030] |

| decisions | SIGHT | P3 | mean |
|---:|---:|---:|---:|
| 6,787.5M | -3.28 | +23.80 | +10.26 |
| 6,830.0M | -3.06 | +23.61 | +10.27 |
| 6,875.0M | -1.77 | +24.94 | +11.59 |
| 6,917.5M | -1.08 | +24.16 | +11.54 |
| 6,960.0M | -1.44 | +23.17 | +10.87 |
| 7,002.5M | -1.44 | +24.64 | +11.60 |
| 7,047.5M | -1.00 | +24.14 | +11.57 |
| 7,090.0M | -1.95 | +25.03 | +11.54 |
| 7,132.5M | -1.61 | +24.02 | +11.20 |
| 7,170.0M | -2.55 | +23.09 | +10.27 |
| 7,220.0M | -2.36 | +23.33 | +10.48 |
| 7,262.5M | -1.52 | +24.36 | +11.42 |
| 7,305.0M | -2.48 | +23.61 | +10.56 |
| 7,347.5M | -2.77 | +23.53 | +10.38 |
| 7,392.5M | -1.45 | +23.58 | +11.06 |
| 7,435.0M | -2.72 | +22.56 | +9.92 |

(Points above 50. One network's mean has a standard error of about 0.4.)

What it does not say:

- The saved networks have had no cooldown, SIGHT has. That SIGHT is ahead of all of them says nothing about a cooled network of this line; the trend is what was measured.
- The 16 networks come from one training, so the interval describes this stretch and is no forecast.
- It cannot tell why: the constant learning rate, the opponents, the size of the network and the inputs are all possible. Two opponents were played; progress against others would not show.
- A rise up to about 7,000M and a fall after it can be read into the table. That was not registered, and is no result.

It fits with what was known: in December the cooled network at 4,960M was level with the one at 3,920M (49.80 [48.39, 51.22], g9q-38), and MAIN7085's network at 7,095M did not beat SIGHT (-0.84 [-1.95, +0.27] with search).

Files: `~/porygon-runs/trend/{RESULT.txt,PICKED,nets-sha,shards}`.
