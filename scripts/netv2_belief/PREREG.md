# BELIEF: what would better guesses about the opponent's sets be worth?

Written 2026-12-16 before any scored data. In the pilot of `scripts/netv2_terminal`, a player who knew the true value of every move would gain about 38 points per game (first order) over
one-turn search, while looking further ahead than 6-8 turns gained nothing more. Part of that gap is hidden information. This test splits it.

**Data** (`scripts/netv2_ledger/belief.py`): the same 1,000 games and 2,473 decisions as the pilot (same seeds, its stored truth). At each, the search of the bot (64 worlds, 8 turns, mean)
is run three times with the same dice: opponent sets DRAWN from what is known (as the bot does), with the real sets of the opponent's Pokemon already SEEN, and with ALL its real sets.
The last two are cheating and are never used to play.

**Measure**: true value of the pick minus that of DRAWN's pick, points per game, 95% interval over games, as in the pilot.

**Rule**, for SEEN:
- lower bound above 0 and estimate at least +2: build honest inference of sets (from observed damage, speed order, and how well the opponent's past choices fit each set).
- upper bound below +1.5: closed, set inference is not worth building.
- otherwise OPEN: the estimate decides its place in the queue, no claim.
ALL minus SEEN is information that nobody can have; the rest of the gap to the truth is errors of the search itself.
At least 38 of 40 shards, and at least 95% of the pilot's decisions reached on the same path.
