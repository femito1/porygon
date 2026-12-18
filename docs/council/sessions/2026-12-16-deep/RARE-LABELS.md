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
