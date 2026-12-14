# Round 1, Claude (written before reading Codex's round 1)

## Diagnosis

The network is taught almost entirely by luck. Two independent 50k-decision gradients have a cosine of 0.004 to
0.009. A choice is worth about 15 points and one game's outcome swings by about 42. Our critic is good at telling
good positions from bad ones (86.5% of variance), yet the one-turn search built on it finds +0.2 points at
decisions where 12 playouts find +2.7. So the critic is poor at telling sibling moves apart, and its errors there
go straight into the advantage PPO learns from.

## Why plain playouts in training probably lose

In win-probability units, a game's outcome variance is at most 0.25. With an exact critic, the per-turn changes
in value form a martingale, so their variances add up to that. Over about 27 turns:

```
  variance per turn     ≈ 0.25 / 27        ≈ 0.0093    sd ≈ 10 points
  with GAE λ = 0.754    × 1 / (1 - λ²)     ≈ 0.0215    sd ≈ 15 points     cost: 1 decision
  one full playout      ≈ 0.42²            ≈ 0.18      sd ≈ 42 points     cost: ~40 decisions
```

A playout carries about 8 times the variance at about 40 times the cost, so as a raw learning signal it is
roughly 300 times less efficient per decision, or 600 for a comparison of two moves. Better targeting will not
close a gap like that. Playouts earn their place only where the critic is WRONG, because they are unbiased. Use
them to correct the critic's ranking of sibling moves, or use one-turn forks scored by the critic, which cost
1 decision each.

## Ideas, ranked

1. **Luck-stripped learning.** Give the critic the moves: Q(full state, my move, their move). Replace the GAE
   trace with one that averages over both players' policies (VRPO, Fan and Farina 2026, NeurIPS), then go further
   than the paper: the simulator can re-roll the dice, so average the next-state value over k re-rolls. What is left
   in the advantage is the effect of my choice. Lower noise also allows a higher λ, hence less critic bias.
   Kill test: a *luck ledger*. Fork real positions by my move × their move × dice seed and split the variance of the
   one-turn value change. If my own move already accounts for most of it, there is nothing to strip.
2. **Contrast critic.** Spend 1 to 5% of compute on forked playouts of sibling moves at positions where the policy is
   torn, and train only the move-difference part of Q on them. Kill test: on held-out forks, does the sibling
   ranking beat the current critic's by enough to turn +0.2 into +1.5 or more?
3. **Practise the live battle.** Between turns, sample hidden teams and run a few PPO steps from the current position on
   a tiny per-battle adapter, then discard it. Kubicek, Lisy and Sandholm (2026) report clear gains in Battleship, above
   the single-step update used by Ataraxos. Kill test: fine-tune on 32 fixed team pairs and measure the gain over the
   generalist on those pairs. Under 3 points means there is no specialisation to harvest.
4. **Fate heads.** Predict how the game ends: who faints, when, who knocks out whom, final HP. This is KataGo's
   ownership target, worth a factor of 1.65 in training cost there. Kill test: linear probes. If the trunk already
   knows these as well as a trained head, drop it.
5. **Regret-chosen starts.** Start a share of games from forked positions where critic and playouts disagree. RGSC
   reports +77 Elo over AlphaZero on small boards. Uniformly random branching HURT in the NeurIPS 2025 Go paper (35%).

## JEPA

No, as the main bet. JEPA earns its keep when the world is expensive to simulate or its raw observations are mostly
irrelevant detail. We have an exact simulator and clean structured inputs. A latent predictor would learn a blurred copy
of something we already have exactly. The JEPA principle worth keeping is "predict what matters about the future, not
all of it", and idea 4 is that principle with targets we can check.
