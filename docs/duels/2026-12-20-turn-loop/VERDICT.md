# Looped transformer for Porygon: verdict of the duel

2026-12-20. Three rounds between a Claude subagent (builder) and Codex (sceptic). I refereed, and recomputed the numbers marked [R] with my own script (`referee-check.py`). Nothing was trained: the forecasts are calculations on stored data plus assumptions. This replaces the turn-loop proposal.

"Point" means one percentage point of winning chance.

## The answer

**Do not build the loop. It is correct in theory, but we should expect no measurable gain from it.**

| What the loop is compared with | Expected gain in games won, points | 80% range |
|---|---|---|
| Our raw network today | +0.64 | −0.36 to +1.97 |
| Our raw network, against Foul Play | +0.32 | −0.56 to +1.37 |
| **The live bot (it already searches)** | **+0.05** | −0.61 to +0.73 |
| The same lessons, taught without a loop | 0.0 | −0.8 to +0.8 (Codex) |
| The same, if the imagined boards were perfect | about +0.3 | not estimated |

These come from the builder's model unless marked. Codex used other assumptions, and also ended at zero for the live bot. For scale, our one-turn search is worth +5.6 over the raw network against Foul Play, and Jaxcalibur is about 4 to 11 points ahead of us, depending on which of our measurements is used.

## The argument

### Symbols

```
o         everything our network is shown now
a, j      our move, their reply
o_k       what we are shown k turns later
V(o)      our network's winning chance, 0 to 100
c_K(a)    average of V(o_K) if we play a now and both sides then play normally
δ(o)      average of V(next board) - V(o);  0 once the game is over
```

### 1. A loop adds no information

A looped network reads only o, so its output is a function of o. The best possible function of o is the same for every network. A loop can help only by making that function easier to represent or to learn.

Our measured weakness is learning: copying the search captured 43.5% of the possible gain on positions seen in training and 3.2% on new ones. More depth has not helped so far: 8 layers judged moves no better than 4 (−0.17 [−0.43, +0.09]).

### 2. What later turns add is exactly the drift

```
                  K-1
c_K(a)  =  c₁(a) + ∑  E[ δ(o_k) | o, a ]
                  k=1
```

*Proof.* V(o_K) equals V(o₁) plus the one-turn changes between them. Take the average of each change, given the board it starts from. ∎

So after the first turn a loop can only add the *drift*: how our network later changes its mind. For a perfectly consistent network this is zero. Ours does drift after unusual moves [R]:

| Up to turn | Variance of the drift against our own network, points² | Against the human-trained network | Shared by both |
|---|---|---|---|
| 2 | 19.1 | 13.2 | 11.4 |
| 4 | 28.3 | 22.8 | 17.9 |
| 8 | 36.5 | 31.5 | 22.3 |

The first turn itself has about 60. The signal a loop would use is therefore real. This condition matters: the loop's state must keep everything relevant about the past, including what we have inferred about hidden teams.

### 3. The same drift can be taught without a loop

**(a) Any loop of K steps equals a plain network.** Copy the block K times, with the same weights. The outputs, lessons and computing are identical. ∎ So a loop can save stored weights, never win games by itself.

**(b) It also equals a network that never imagines anything at play time, under one condition.** Suppose the learner predicts a weighted sum of its lessons, Σᵢ sᵢ(o,a,j) · labelᵢ, and the weights sᵢ do not depend on the labels. Let H be any rule that turns a table of move values into one value: an average, or "take the best move".

```
w₀ = V ,      w_k(o) = H[ ∑ sᵢ(o,a,j) · w_(k-1)(o'ᵢ) ]
                          i
```

Unrolling the learnt step at play time obeys this recursion. So does training K rounds, each using the last round's answers as labels. Both start from V, so they agree for every K. ∎ This holds even when the loop chooses better moves on its imagined turns.

**Where (b) stops.** Networks trained by gradient, like ours, do not meet the condition exactly, and the difference can go either way. Codex built a case where a loop beats a *shallow* network: folding a line four times gives 16 pieces with 8 units in sequence, against at most 9 with 8 units side by side. Nothing we have measured shows that Pokémon needs this.

### 4. At play time the loop is noisy

The drift must be read from sampled futures, because one average board gives wrong values: a 50% knock-out worth 80 or 20 is not "a half-dead Pokémon". One pair of sampled futures has a noise variance of 378 points², against a signal of 22 [R]:

```
                               signal
share of the drift kept  =  ─────────────────────
                             signal + noise / M            M = imagined futures per move
```

| Futures per move | 8 | 16 | 32 | 64 | 256 |
|---|---|---|---|---|---|
| Share of the drift kept | 32% | 48% | 65% | 79% | 94% |

This is with perfect imagined boards; a loop that averages its last step does somewhat better. A network taught the answer in advance pays this noise in training and not in every game.

## If we ever build one: the exact form

This is the builder's design with the faults Codex found repaired. The repairs marked ◆ are mine and have not been run. The basic step is coded and checked in `builder-check-2.py`.

- **Place:** after the existing network, which stays unchanged. One small step, with the same weights every turn. Use it for raw play and at the first move of the search, never inside the search's own playouts.
- **Depth: 3 turns, so 2 loops.** ◆ The best depth depends on how much accuracy each imagined turn keeps, which nobody has measured. On rare moves, with a realistic first turn, 3 turns are best at 95%, 2 turns at 85–90%, and 1 turn at 80% [R].
- **Width:** the two best moves, 32 futures each ◆. This costs about 7.5 passes of the current network.

```
State       z₀ = LIN(x)                         21 tokens × 64      x = our network's output, 21 × 256
Opponent    e ~ p(e | o), fixed for the whole future                learnt ◆
Our move    t_a = z[token of a] + kind(a)                           64
Reply       j ~ softmax ⟨t_j , R[z_field, z_ours, z_theirs, e]⟩     64
Chance      c ~ softmax PRIOR[z_field, t_a, t_j]                    8 codes, random start ◆

Step        z' = first 21 tokens of  B₂( B₁( [z ; t_a ; t_j ; code(c)] ) )

Our next    a' ~ softmax PI[z'_a, z'_field, z'_ours, z'_theirs], over moves the step marks legal ◆
            after a switch, the move tokens are rebuilt from the new Pokémon's own moves ◆
End         draw "game over" from the step; a finished future stops and adds nothing more

                             32
Score       ĉ(a) = q(a) + s/32 · ∑ [ g(z₁) + g(z₂) ]
                            m=1

Choice      logit'(a) = logit(a) + β · ( ĉ(a) - average of ĉ over the moves looped ) / 100
```

- **q(a)** is the value after one turn, from a separate loop-free head. **g** reads the expected drift from a board.
- B₁ and B₂ are our normal block at width 64. Their last layers, and g's, start at zero. β = 0 is exactly today's network.
- s (0, ½ or 1) and β are chosen on one set of games and reported on another.

**Losses**, on real next boards and on the loop's own boards after 1 and 2 steps:

```
L =   smallest squared error over the 8 codes / 1344   + 0.1 · average over the codes
    + log loss( code , reply , opponent type , game over , legal moves , active Pokémon )
    + KL( today's policy ‖ PI )
    + ( g - [ V(next) - V(now) ] )² / 129              only on turns without a forced move
    + ( q - V(next) )² / 84.5                          differences between moves only
```

**Data.** Games in which one random legal move is forced at one random point and then played on, half against our own network and half against the human-trained one. Budget: 32 M positions for q and 44 M turns for the step.

**Error bound.** Let e_k be g's error on real boards, f_k the extra error from imagined boards, and σ²/M the sampling noise:

```
                         2
error of the mean  ≤  error(q) + ∑ ( e_k + f_k )          total error² = (error of the mean)² + σ²/M
                        k=1
```

It grows in proportion to the depth, not faster, and every term can be measured.

## The test that would overturn this verdict

1. Train the step, and a direct head without a loop, on the same 4 M turns.
2. On 80,000 new games, measure how much of the real drift each one explains.
3. Go on only if the loop explains at least twice as much, with the lower 95% limit above 2 and the correct sign. Otherwise stop for good.

Twice as much would still be worth only about +0.07 points, and five times +0.27. **I therefore advise against running even this test now.**

## What each side got wrong

| Claim | Outcome |
|---|---|
| My table of gains from perfect foresight (0.74 to 1.23 points a decision) | Wrong, withdrawn. Approximate values: 0.34 at 1 turn, 0.71 at 4, 0.95 at 12 [R] |
| Builder: sharing weights never saves lessons | Wrong. It can, depending on the amount of data |
| Builder: the loop-free head costs at most 11% | Wrong. It was 31 to 62%; the repaired head costs 7 to 14% |
| Builder: +1.5 points for the loop-free head | Now +0.63 [−0.37, +1.94], and +0.05 for the live bot |
| Codex: its 929-game test would settle the loop | Too small for a lead of 0.10 a decision (34% power). It needs 3,713 games |
| Codex: 2 turns are best, because accuracy falls 5% a turn | The 5% is an assumption; under it, rare moves favour 3 or 4 turns |

**Still open between them:** the best depth, whether the table of replies earns its cost, and whether our learning curve has already gone flat. None of these changes the answer for the live bot.

**Weakest part of the verdict:** the gain forecasts stretch a learning curve far beyond the data it was measured on. The proofs do not depend on that; the sizes do. The drift was measured on rare moves only.

## What this means for the plan

- **The turn loop is no longer the candidate for the one big network change.** The loop-free head does not earn that place either: it too is worth about +0.05 for the live bot.
- **What looked useful:** foresight depends on the opponent. Correcting our network with the drift seen against the *right* opponent removes 29.0 and 17.4 points² of error. Using the *other* opponent's drift removes only 13.0 and 2.4 (Codex's measurement; I checked that its two data sources use separate dice).
- This points to *who we simulate*, not to the shape of the network. That is what the third-opponent test, now running, measures. Its result decides the next step.

## Sources

Rules and facts: `BRIEF.md`. Builder: `builder-1.md`, `builder-2.md`, `builder-3.md`. Codex: `codex-1.md`, `codex-2.md`, `codex-3.md`. Each has a script beside it.
