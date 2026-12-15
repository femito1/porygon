# VALUEFIT2: does a critic trained on the outcomes of search games improve the search? (registered 2026-12-15, before any game)

Replaces VALUEFIT (OVERNIGHT-RESULT.md), which compared the original network with itself: 800 games were too few, its one learning rate overfitted at once,
and "keep the best epoch" kept the untouched network. User request: a fair test, large enough to mean something.

**Network.** Live G9q 4.970B (sha256 8e110c66…). It plays every move, supplies the priors and the opponent replies, and is the raw opponent, in every arm.
Arms differ only in the critic that scores the search's leaves (`honest.py --leaf-net`).

**Data.** 10,000 new team pairs (20,000 games), seeds 8267000 + k, k = 0…99, 100 pairs each. Set S: the focal side plays honest one-turn search (16
worlds) against the raw network. Set R: the same teams and seeds, raw against raw. Every joint decision of the focal side is saved with the game's final score.
That is 25 times VALUEFIT's data.

**Fit** (`critic_fit.py`). Pairs are split 70 / 10 / 20 into train, select and gate, by pair id, the same in S and R. Binary cross-entropy to the final score. Runs:
the value head alone at Adam 1e-6, 3e-6, 1e-5, 3e-5, 1e-4 (up to 10 epochs), and a full separate copy of the network at 1e-6, 3e-6, 1e-5 (up to 3
epochs). The trained checkpoint with the lowest select loss wins. The untouched network is not a candidate. Critic S is fitted on S and critic R on R by the same
procedure.

**Gate, before any match.** On S's gate pairs (about 2,000 pairs, 4,000 games, used for nothing else), critic S must have a lower log loss than both
1. the original critic, and
2. the original critic with a two-parameter recalibration fitted on the train pairs, since merely rescaled probabilities are not better judgement,

with both 95% intervals (pairs resampled) above 0 and both gains at least 0.001. It must also really judge differently: its win probability must move by at least 0.01
on average, since the value gaps that decide a move are a few hundredths. Without this, a critic that hardly changed could pass on a tiny gain and the match would
again compare the network with itself. If the gate fails, the lane stops and plays no match. The conclusion is then that 20,000 search
games do not give a better critic by these two recipes. The learning curve (a tenth, a third, all of the train pairs) says whether more games look worth it.

**Match, if the gate passes.** ORIG, S, R critics in identical search against the raw network, 64 shards × 80 pairs = **5,120 pairs per arm**, seeds 8267200 + k,
all arms on the same teams. Last night's paired spread (0.32 per pair) gives a 95% interval of about ±0.9 points, and over 90% power at a true gain of
+1.5. One look, at the end.

**Rule on S − ORIG** (paired, 95%):
- **ADOPT** if the lower bound is above 0.
- **SHELVE** training the critic on search outcomes if the lower bound is at or below 0 and the upper bound is below +1.5.
- **OPEN** otherwise.
S − R, secondary: the gain is due to search games, rather than to any new outcomes, only if its lower bound is above 0. R − ORIG is reported.

**Completeness.** As in NOISE-VALUEFIT-PREREG.md: own seed, end record, one game per seat, at least 98% of pairs in every arm and data set, else no
verdict. A shard that fails is played once more with the same seed. Forecasts: Claude: 35% that the gate passes; if it does, S − ORIG +0.5.
