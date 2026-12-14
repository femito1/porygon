# Dossier: find an idea that changes the game

The task is a bot for Pokémon Showdown random battles (gen 9 first, gen 4 second). Two players, zero sum,
simultaneous moves, hidden teams drawn from a known generator, heavy dice (damage rolls, critical hits,
misses). A battle lasts roughly 25 to 30 decisions per side. The goal is the strongest bot in the world.

## Where we stand

- Our net: 5.8M-parameter entity transformer (d 256, 6 layers, 8 heads). Tokens: field, 6 own Pokémon, 6
  opposing Pokémon, 4 moves, 4 moves-with-Tera. Attention is biased by a computed damage and speed matrix.
  Pointer policy head. The value head predicts win probability from the field token and the mean of the 12
  Pokémon tokens. Auxiliary heads predict the opponent's hidden sets, unseen species and next action.
  It has no memory of earlier turns.
- Training: PPO self-play, 75% against itself and 25% against old snapshots, γ 1 (check `train.py`), GAE λ 0.754,
  batches of about 50k decisions, learning rate 7e-5. ~4.97 billion decisions done at ~1,700 decisions/s
  on one A30. Reward is the final win or loss.
- Strength: 60.8% raw and 61.6% with one-turn search against Foul Play at 200k iterations (a classical
  MCTS bot; a benchmark, not a training target). Against our own frozen checkpoints, progress has been flat:
  4.95B scored 49.3% [47.3, 51.3] against our 3.9B-era best.
- Rivals (their own reports): MissingNo.Zero, 10.5M parameters, PPO, 71% raw and 81% with search against
  Foul Play at its own budget. PSBot: five different training lines all converged to one strength.

## What has been tried and closed

| Attempt | Outcome |
|---|---|
| Deeper search (3-ply, NNUE leaf, selective deepening) | no gain over one-turn search |
| Expert iteration on one-turn search, hard labels | harmful, 48.2% |
| Same, soft labels | null, 50.2% |
| GAE λ 0.5 | worse |
| Entropy schedules, EMA/SWA weights | null |
| Twice-wider net from behaviour cloning; human data | null |
| Dense Tera exploration targets; showing our own Tera | null, 50.7 and 50.65 |
| Batch size geometry (K2) | killed. Cosine between two independent policy gradients: 0.0039 at 8,192 decisions, 0.0238 at 32,768 (corrected after round 4; first written as full batches); gradient clipped on 100% of steps at 8,192, never at 32,768 |
| Privileged state critic (K4): small head on a frozen trunk, given a bag of the opponent's true set ids, fitted to the final result, offline | killed. Score-gradient error 26% worse than a fresh public head |
| History tokens (K5), recurrent belief (K6) | killed at offline gates |
| Information-set-consistent one-turn search (K1) | stopped, belief calibration failed |
| Dedicated exploiter trained against a frozen checkpoint | found nothing, 50.5% |
| Hand-written turn-level tactical rules (about ten) | all null |
| Aligning policy random numbers between paired playouts | null, variance ratio 1.07 |
| Allocating playouts by predicted variance | null |

## What we measured about decisions

Playouts: from a real turn-5 position, force each of 4 candidate moves, then let the raw policy play both sides
to the end. The playouts used the TRUE hidden state, so they are optimistic.

- 192 positions × 4 moves × 16 playouts. Held-out gain of picking by playout mean, at that one decision:
  n=1 +0.1, n=4 +1.5, n=8 +2.3 [0.3, 4.3], n=12 +2.7 [0.5, 4.9] win-rate points. Three other position sets
  (256 to 384 positions, n=6): +1.9, +3.8 [1.8, 5.8], +1.9.
- Model-based ceiling with unlimited playouts: 8 to 10 points at one decision.
- One-turn search gained +0.2 [−0.9, +1.3] at the same decisions. A ridge ranker on the net's features +0.4
  [−0.5, +1.3].
- Outcome sd inside one position is 41 to 43 points. Between positions, 25 to 29. The true sd of action-value
  differences is about 15 to 17 points. Pairing playouts by shared seeds cuts variance only 5 to 7%.
- The net's value head explains 86.5% of variance in its own λ-returns. That is a between-position number.

## Compute and tools

- One A30 (main run), one A40, one A16 and one T4 on a university cluster; 3-day jobs, about 60 CPU cores for
  everything. No multi-GPU runs. Decisions cost about 0.6 ms all-in.
- An exact simulator in Node that can be saved, restored, reseeded and forked (`scripts/netv2_early_turn/clone.js`,
  `pilot_host.js`, `pilot.py`). An MIT-licensed exact Rust simulator also exists (pikapro-engine, with `Battle.fork(seed)`).
- The team generator is public, so hidden teams can be sampled.

## Hard rules

General strength only: never model or exploit Foul Play's decision rule. No distilling another team's bot.
Live games are for evaluation only. No change to a running job.
