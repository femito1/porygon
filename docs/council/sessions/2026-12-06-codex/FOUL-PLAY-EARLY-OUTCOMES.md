# Early wins and losses against fixed-budget Foul Play

Turning on Lookahead2 through turn 15 increased wins before turn 25
from 296 to 371. Wins at turn 25 or later fell from 881 to 820.
The point estimate for total wins rose by 14 games out of 2,000
per arm. Early losses fell by 25 games, and the interval includes
both a reduction and an increase.

| Outcome across all games | Raw | Early search | Early search minus raw, percentage points (95% CI) |
|---|---:|---:|---:|
| Win before turn 25 | 14.80% | 18.55% | +3.75 [+1.62, +5.88] |
| Loss before turn 25 | 17.80% | 16.55% | −1.25 [−3.30, +0.80] |
| Still playing at turn 25 | 67.40% | 64.90% | −2.50 [−5.01, +0.01] |
| Win at turn 25 or later | 44.05% | 41.00% | −3.05 [−5.88, −0.22] |
| Loss at turn 25 or later | 23.35% | 23.90% | +0.55 [−2.02, +3.12] |
| Final score | 58.85% | 59.55% | +0.70 [−2.20, +3.60] |

This retrospective analysis reuses 1,000 matched team pairs from the
registered 200k-iteration Foul Play trial, with two mirrored games per
pair in each arm. Every game counts at each cutoff. There were zero ties.
The win, loss, tie, and still-playing categories are exhaustive at a
cutoff. Intervals are ordinary pointwise 95% intervals on the 1,000
within-pair differences, with the two mirror games averaged first.
The turn-25 cutoff follows the earlier diagnostic. A secondary cutoff
through turn 15 is available in the data. The registered final-score
decision remains inconclusive.

The observed shift toward earlier wins makes early win rate alone a
poor target for rescuing fast losses. The next tactical study can log
first-knockout timing and the focal side's selected actions through
turn 15 on fresh Foul Play games. A concrete mechanism to test is
whether the active Pokémon faints before executing its selected move.
The action comparison should use positions selected before either
player acts, paired terminal continuations, and final score as the
strength endpoint.

The extraction verified the original input hashes, reproduced the
primary audit, and matched all 4,000 client and server turn counts.
The compact records preserve each outcome's arm, team pair, mirror
game, and terminal turn. The score script needs only Python's
standard library.

```sh
python3 docs/council/sessions/2026-12-06-codex/evidence/early-fp-outcome-timing/recount.py \
  docs/council/sessions/2026-12-06-codex/evidence/early-fp-outcome-timing/outcomes.csv.gz
```

[Registered trial](FOUL-PLAY-EARLY-SEARCH-PREREG.md)
· [Primary verdict and source hashes](evidence/early-fp-primary-20261209.json)
· [Outcome data, extraction, and recount](evidence/early-fp-outcome-timing)
