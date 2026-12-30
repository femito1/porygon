# FORESEE: can a small network foresee part of the luck, without any extra game?

Registered 2026-12-30, before any of its battles is played. Design: Codex astra's fourth and fifth answers (`docs/council/astra-20261227/DECISION-8.md`). This file writes it down as the program does it.

## The question

The learning signal of the whole network becomes 1.64 times cleaner when the move not taken is simulated too (`scripts/netv2_pairgrad`), but the simulation costs about as much as it gains. Part of the luck can be known without it. The network rates a position from what one player sees; the training knows both teams, and it knows which move the opponent has already sent in. If a small network can say from that how much better or worse than expected this will turn out, whatever move we draw, that part can be taken out of the advantage before the network learns from it.

## What is known

On old records (`ledger_check.py`, `luck_check.py`): a perfect predictor that sees the true position takes out 42.9% [33.1%, 52.4%] of the squared advantage, R = 1.75; for R = 1.5 a real one must find 78% of that. The difference of the two players' values alone gives 3.3%. Astra and I expect a failure more likely than a success.

## The predictor

- **It sees** (1,310 numbers): what the learner's network makes of both players' positions (the input of its value head, 512 each: the learner's own view, and the opponent's view as the learner's network sees it), both values, our probabilities of the 14 moves, the move the opponent has sent in (which of the 14, and the network's vector for it). **It never sees** our own drawn move, damage, move order or anything later. Nothing of it reaches the player.
- **It is fitted once**, before the measurement, on 524,288 decisions where it is used (32 parts of 16,384, seeds 9149500 to 9149531, whole battles): two hidden layers of 128, GELU, three passes, AdamW at 0.001, batches of 1,024, inputs brought to mean 0 and spread 1, least squares of A - B with weight w = 1 - 2 pi(a) + sum pi^2. A: the ordinary whole advantage (gamma 0.9999, lambda 0.754). Nothing is chosen or stopped by results.
- **It is used** where both sides choose at once and the opponent is a network (itself, a fixed one, an old one): the gradient is (A - B) grad log pi(a). Everywhere else, also against the simple bots, the ordinary one; these decisions count as well.

B does not depend on our drawn move, so the mean of the gradient stays the same.

## The measurement

As in `scripts/netv2_pairgrad/PREREG.md`, first number: `sight-300.pt` (a99f350ed3659e31), never changed, the training's mixture of opponents, 128 blocks of 1,024 of the learner's decisions from battles of their own (seeds 9149000 to 9149127), the whole network's policy gradient without clipping, both ways from the same decisions. **R** = the sum over the 64 pairs of blocks of the squared distance between their ordinary gradients, divided by the same for the corrected ones. Interval: 10,000 resamplings of the pairs. Scored once, with all 64 (`score.py`).

- **CLOSED** if R is below 1.5 or its lower 95% end is not above 1. Then this whole direction, making the learning signal cleaner, is closed as well, without another variation.
- Otherwise the time is measured as for the pairs (`scripts/netv2_pairgrad/PREREG.md`, second number, same groups and the same bar: R / C at least 1.5 with the lower end above 1), with a program registered before its first run.
- **INVALID**, repair and new seeds, if the two gradients do not have the same mean (random signs, p below 0.001).

## Place and budget

Three hours of a T4. Amended 16:59Z, before its first battle: the person asked for it at once, so it runs on dove01's T4 beside the stopped games of the helper (`scripts/netv2_pairgrad/now.sh`), at the same time as the timing of the pairs on dove02; it measures no time itself. State in `~/porygon-runs/foresee` on the cluster. The games to learn from are not kept; the predictor and the 64 results are.
