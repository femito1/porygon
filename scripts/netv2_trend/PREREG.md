# TREND: does the main line still get stronger? Registration

Written 2027-01-01, before any game; fixed by the commit that adds this file. Codex astra asked for it (`docs/council/astra-20261227/DECISION-9.md`, section 5): "a cheap measurement of the raw strength trend across the main line's saved sighted checkpoints", on an evaluation card, without any automatic promotion.

**Question.** The main training has seen its own Tera types since 6,785.6M decisions. Its network at 7,095M, after a cooldown, did not beat the live one (MAIN7085: -0.84 [-1.95, +0.27] with search). Is raw strength rising, flat or falling along the line?

**What is played.** 16 saved networks of the line, evenly spaced in decisions from the first one after the change to the newest one at the start of this measurement (the saved network nearest to each of 16 equal steps; written to `NETS` before the first game). Each plays raw (no search, temperature 0.5) against two fixed opponents: SIGHT (`7969697382c42b9d`), which comes from this line, and P3 (`620146b08a5302ff`), which learned from people. 3,200 pairs of games with the same teams both ways round against each opponent, 8 shards of 400, the same teams for all 16 networks (seed 9140301 against SIGHT, 9140302 against P3, used nowhere before). 102,400 pairs, about an hour and a half on the A40. The match code is the pinned one of NOAUX and TERAMATCH.

The saved networks have not had a cooldown, SIGHT has. So their distance to SIGHT says nothing about a network that is ready to play; only the trend counts.

**Number.** S(t): the mean of the two opponents' scores of a network, in points above 50. The slope of S over decisions by least squares, in points per 100M decisions, with the 95% t-interval from the 16 points' own scatter (14 degrees of freedom), which also covers the ups and downs from one saved network to the next. Besides: the same slope against each opponent alone, and the interval from resampling teams.

**What is said.** RISING if the interval's lower end is above 0; FALLING if the upper end is below 0; otherwise NO TREND SHOWN, with the interval. One score, no extension. Nothing is promoted or stopped by it: Astra gets the numbers.

If more than 1% of the games of a pairing are void, the measurement stops without a score.
