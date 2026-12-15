# VALUEFIT2: does a critic trained on the outcomes of search games improve the search? (registered 2026-12-15, before any game)

Replaces VALUEFIT (OVERNIGHT-RESULT.md), which compared the original network with itself: 800 games were too few, its one learning rate overfitted at once,
and "keep the best epoch" kept the untouched network. User request: a fair test, large enough to mean something.

**Network.** Live G9q 4.970B (sha256 8e110c66…). It plays every move, supplies the priors and the opponent replies, and is the raw opponent, in every arm.
Arms differ only in the critic that scores the search's leaves (`honest.py --leaf-net`).

**Data.** 10,000 new team pairs (20,000 games), seeds 8267000 + k, k = 0…99, 100 pairs each. Set S: the focal side plays honest one-turn search (16
worlds) against the raw network. Set R: the same teams and seeds, raw against raw. Every joint decision of the focal side is saved with the game's final score.
That is 25 times VALUEFIT's data.

**Fit** (`critic_fit.py`). Pairs are split 70 / 10 / 20 into train, select and gate, by pair id, the same in S and R. Binary cross-entropy to the final score. Two
recipes: the value head alone at Adam 1e-6, 3e-6, 1e-5, 3e-5, 1e-4 (up to 10 epochs), and a full separate copy of the network at 1e-6, 3e-6, 1e-5 (up to 3
epochs). Each recipe keeps its trained checkpoint with the lowest select loss. The untouched network is not a candidate. The R critics are fitted on R the same way.

**Diagnostics, not a gate.** On the gate pairs (about 2,000, used for nothing else): log loss of every critic against the original, and against the original with a
two-parameter recalibration, with 95% intervals (pairs resampled); mean change of the win probability; the learning curve at a tenth, a third and all of the train pairs.
Codex's audit (R15): average log loss can miss better choices between sibling moves, so it must not decide whether the match is played.

**Probe: is there anything to test?** 32 shards × 20 pairs for each S critic, seeds 8267100 + k, ORIG search. Every searched decision is also scored with the S critic on the
same forks. A critic is able to play the match if it would change at least 5% of searched decisions. Of the able ones, the lower select loss plays, and the R critic of the same
recipe is its control. The probe's game scores are not looked at for this. If neither S critic is able, no match is played: these recipes, on 20,000 games, leave
the search's choices nearly as they are. The 5% is a budget cut-off: it says nothing about strength, and can miss rare but decisive changes.

**Match.** ORIG, S, R critics in identical search against the raw network, 64 shards × 80 pairs = **5,120 pairs per arm**, seeds 8267200 + k,
all arms on the same teams. Last night's paired spread (0.32 per pair) gives a 95% interval of about ±0.9 points, and over 90% power at a true gain of
+1.5. One look, at the end.

**Rule on S − ORIG** (paired, 95%):
- **ADOPT** if the lower bound is above 0.
- **SHELVE** training the critic on search outcomes if the lower bound is at or below 0 and the upper bound is below +1.5.
- **OPEN** otherwise.
A pair that is missing in either arm could hide a difference, so ADOPT must also hold when every missing pair of the 5,120 counts as 0 for S and 1 for ORIG, and SHELVE when
it counts the other way round. If not, the result is OPEN.
S − R, secondary: the gain is due to search games, rather than to any new outcomes, only if its lower bound is above 0. R − ORIG is reported.

**Completeness.** As in NOISE-VALUEFIT-PREREG.md: own seed, end record, one game per seat, at least 98% of pairs in every arm and data set, else no
verdict. Each shard is checked before it counts (`shard_ok.py`): seed, networks by hash, mode, end record, one game per seat, at least 95% of its pairs, and a dump that
agrees with its scores. A shard that fails is played once more with the same seed. A dead worker's shard is freed after 4 hours, once. A
shard's results and dump are committed together, by one rename, and never change after it. Every later step reads only the list of committed shards, fixed once when the phase ends. The rule is applied
to unrounded bounds (`vf2_decide.py`). Forecasts (Claude): 80% that a critic
is able; then S − ORIG +0.5.
