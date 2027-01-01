# NOAUX: result (scored once, 2027-01-01 21:23Z)

**CLOSED: the side tasks stay, and they earn their place.** Trained without them for 69.0M decisions from the same start, in the same time, on the same card, the network is **-1.61 [-2.06, -1.17]** points against its control (raw, 20,000 pairs with the same teams both ways round; as side A -1.70, as side B -1.53; no void game).

| | control (side tasks, weight 0.1) | NOAUX (weight 0) |
|---|---|---|
| decisions | 69.0M | 69.0M |
| wall time | 15.32 h | 15.20 h (-0.7%) |
| running mean of the gradient in the 22 parameters of the side heads, at the end of each stage | 9e-04, 9e-04, 7e-04 | 6e-45 each |
| network after the cooldown | `80375f5537c0fe1b` | `571ff8157673899c` |

- Rule: CLOSED if the upper end is below +1. Here it is below 0. Astra had expected between -1 and +1.
- One training on each side: the interval covers the games, not the luck of a training run. A second pair was not trained.
- What the side tasks are: the network also has to guess the opponent's hidden items, abilities, Tera types and moves, the Pokemon that have not been seen, and what the opponent chooses next. They make up 4 to 5% of one minibatch's gradient.
- What it does not say: whether a larger weight or other side tasks would help more. That was not tried.

Files: `~/porygon-runs/noaux/eval/RESULT.txt`, `~/porygon-runs/noaux/STATUS`.
