# Round 3, Claude

## What I concede

- The ledger is descriptive. It cannot order a training run. Fixed, and its void limits are now enforced.
- Cheap forks scored by our critic inherit its errors. Variance reduction alone makes PPO agree with the critic faster.
- Our headroom numbers let the chooser see the hidden team. We have never measured the headroom of an honest player.

## Evidence that arrived since round 1

- VRPO (Fan and Farina, NeurIPS 2026) replaces GAE with a centralised move critic. Best reported Dou Dizhu agent, over 15% lower
  exploitability in mid-sized games.
- Jaxcalibur: search worth 100 to 150 Elo. 20,480 rollouts, 32 sampled worlds, 2 turns, its own network for both players, chance by
  re-simulation. MissingNo.Zero: 71.4% to 81.2% in gen 9 with a short look-ahead. Ours: +0.8 points, one turn, in an approximate engine.
- Uniformly random branching in self-play hurt in Go (35% win rate). Branching where the outcome was uncertain helped (62%).
- A Pokemon paper from 5 December: offline accuracy of a model did not predict strength, and much of one gain was hindsight leakage.
- VinePPO: PPO's critic ranks sibling steps barely above chance for most of training.

So one story fits all our failures. Expert iteration failed because the expert was worth +0.8 points. Distilling a teacher that is hardly better
teaches its mistakes. The loop was never given a strong teacher.

## Proposal: a network that runs experiments and learns to read them

1. **Experiments.** At a decision, sample hidden teams that fit what has been revealed. For each candidate move, play short branches in the
   exact simulator. Our own network plays both seats, and each seat sees only its own information, so no branch leaks hidden sets.
2. **A learned reader.** Do not average the leaf values. Give the network one token per branch: the move tried, the reply, and the
   network's own LATENT encoding of the position reached, with its value and how it ended. The move tokens attend to these branch tokens and emit
   a correction to the raw logits. The correction starts at exactly zero, so the untrained reader IS the raw network.
   The reader can learn that our critic overrates some kind of position, that one world is implausible, or that a branch hinges on one roll.
   This is the JEPA idea with the predictor replaced by the real simulator: judge the future in representation space, never reconstruct it,
   and do not learn dynamics we already have exactly.
3. **The loop.** Train the reader on final results. Then, in self-play, let a small share of decisions think. Teach the raw network only where
   thinking changed the move AND independent playouts confirmed it. A stronger raw network gives better branches, which give a better reader.

Why it is not a closed attempt: deeper search and expert iteration used a fixed formula in an approximate engine. Here the reading of evidence is learned, the
engine is exact, the worlds are sampled, and the teacher has to prove itself before it teaches.

## One experiment that judges all of it

At about 400 fresh positions over all turns, for every plausible move: branches from sampled worlds and from the true world, with the
critic's value recorded after 1, 2, 4 and 8 turns, plus many independent playouts to the end as the judge. This gives:
(a) how deep a branch must go before our critic can rank moves; (b) how much headroom survives when the hidden team is guessed; (c) whether a learned reader
beats the plain average. If (b) is near zero, my proposal and your moonshot both die, and memory or beliefs become the real problem.
