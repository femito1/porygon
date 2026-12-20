# Builder, round 3: final text

Numbers in tags are sections of `builder-check-3.py`. I have not opened `codex-3.md`. Points: winning chance × 100. o is what our network sees, a our move, j their reply, o' our next board, V₀ the parent's critic.

## 1. Answers to codex-2

**Conceded**

- **T2, T3.** Codex's limit is sharper: sharing is empty up to 128 outputs at 3 turns and 36 at 8. "Saves no label" does not follow. T3 is no prohibition. [T]
- **T7.** Pivot moves let the opponent choose again inside the turn, so the one-turn law depends on their type. [T]
- **T8.** Real games weight opponent types by what o reveals, not by ½. [T]
- **T9.** A raw-frequency table is just the sample mean. The saving is unproved. [T]
- **Cost.** 31% is right with ten move slots; with all 24 it is 62%. [D, 1]
- **The .45 standard error** is not a bound; errors must come from leaving out games. **The 1.6× pairing claim** is withdrawn.
- **Scaling.** A flat curve fits too; I raise its probability from 15% to 30%. [A]
- **Pooling turns 1 and 2.** The break-even is 13.0 worlds per type. Averaging means "use half of the drift" (drift = change of the critic after turn 1). The best fraction is 0.21 / 0.49 / 0.79 / 0.94 at 1 / 4 / 16 / 64 worlds, so I add a factor s. [D, 2]

**Rebutted**

- **Match size.** Both are right, for different matches. My +1.5 was the score *against the parent*: 8,711 independent games of spread 50, or 4,356 pairs. Codex's 17,423 pairs compare two networks against a *third* player. My text omitted this. At +0.76: 16,967 and 67,867 pairs. [D, 3]

## 2. Repaired designs

**A. Loop-free head.** Replaces in `builder-1.md` the Q4 lines p(j|o,e), c(a), f and u, the 11%, T7, T8, and the label in Q5.

```
p(j|o) = softmax( ⟨E, η_j⟩ + b_kind(j) )          E: 32 learned numbers; η_j: the reply's 32 numbers
u(a,j) = 10 · MLP(138→32→1)                       the two switch flags stay; no opponent type
c(a)   = Σ_j p(j|o) u(a,j)
y_a    = V₀(o'_a) + s · G(o'_a)                   label; 0 or 100 if the game ended
G      = MLP(1024→64→1) on the frozen parent's [field, mean ours, mean theirs, mean moves]
```

- Dropping the type repairs T8: log loss on games with a randomly drawn type learns the reply law already weighted by what o reveals. Pivot choices are averaged inside u for the same mixture, which repairs T7. [T, for that mixture]
- G predicts the drift from turn 1 to turn 4, for training only. Three rounds on round 2's forced-move games: target = V₀(o') - V₀(o) + (previous round's G at o'), starting from zero.
- s ∈ {0, ½, 1} and the strength β are chosen on one set of new games, reported on another.
- The old opponent head is not called. Cost: **7.2%** of the trunk at 10 slots, **14.4%** at 24. [D, 1]

**B. Loop.** Replaces in `builder-2.md` only: q̂ becomes head A with label V₀(o'_a), and g is multiplied by s. Its chance code covers pivots.

## 3. How general is T13?

**[T14]** Let a one-step learner predict, at any board o and action pair (a, j), a weighted sum Σ_i s_i(o,a,j)·(label_i), whose weights s_i depend on the inputs but **not on the labels**. Least squares and ridge on fixed features, kernel methods and nearest neighbours are of this kind. Let H be **any** rule that turns a board's table of predicted action values into one value: the parent's average, the maximum over our moves, or a game value. Then these are equal for every number of turns K:

- *loop-free:* K rounds of regression, each using H of the previous round as label;
- *loop:* unrolling the learnt law (next board i with weight s_i) at play time, applying H at every imagined board.

*Proof.* Both satisfy w₀ = V₀ and w_k(o) = H[ Σ_i s_i(o,a,j) · w_(k-1)(o'_i) ]. ∎ (Numerically: within 6·10⁻¹⁴. [D, 4])

**So yes: with choice on imagined turns the equality still holds**, if the loop-free labels use the same maximum.

**Where it stops**

1. *A loop on one mean board.* The maximum of averages never exceeds the average of maxima; the toy loses 3.4 points. Round 2's T13 used mean features, so it covers averages only. [T; D, 4]
2. *A loop on sampled branches.* A maximum over noisy means is too high: +1.2 points with 8 samples a move in the toy. A full tree, 4 moves × 8 branches for three turns, costs **1,988 trunk passes** instead of 5.6. The loop-free head's errors inflate a maximum too: one network should choose, a second value. [D, 4]
3. *Networks trained by gradient.* Their weights depend on the labels. Equality can break **in either direction**.
4. *Changes at play time.* A loop can change K, the policy or the reply law without new lessons. A loop-free head must be retrained. This is the loop's one proved advantage.

## 4. Final list

**I sign**

1. A loop adds no information. Beyond turn 1 it can add only the critic's drift (T10).
2. That drift is real after forced rare moves: 17.9 points² shared by both opponents at turn 4, against about 60 for turn 1. [M]
3. Under T14 a loop equals a loop-free head trained on bootstrapped labels, with or without choice on imagined turns.
4. **Do not build a loop now.** Order: head A with s = 0, then s > 0, then the test below.
5. **If one is ever built:** after the trunk, not inside it, as in round 2: one action-conditioned step with the same weights every turn, 8 branches, never a mean board, turn 1 from head A, only s·g added. Raw play and search root only, never inside playouts.
6. **Best K.** For labels played out to turn K: 1. For labels built from one-turn steps: 4, provided each turn keeps at least about 0.95 of the previous turn's correlation; 2 from about 0.84; below that 1. The retention is unmeasured. [D, 5]
7. **Expected gain, median [80%], points a game** [A, 6]:

||head A|loop|
|---|---|---|
|raw against parent|+0.63 [-0.37, 1.94]|+0.64 [-0.36, 1.97]|
|raw against Foul Play|+0.32 [-0.56, 1.37]|+0.32 [-0.56, 1.37]|
|live search against Foul Play|+0.05 [-0.61, 0.73]|+0.05 [-0.61, 0.73]|

8. Even *perfect* imagined boards would lead head A by only about **+0.3** at this budget: the drift itself is learnt poorly (share 0.13). [D, 6]

**Cheapest deciding test.** Train the step, G, and a direct head predicting G(o') from (o, a) on the same 4 M transitions. Take 80,000 new forced-move boards, one a game. R = share of G(real o') explained by imagined boards ÷ share explained by the direct head. *Go on only if the one-sided 95% lower limit of R is above 2; otherwise stop for good.* R = 2 is worth +0.07 points, R = 5 +0.27. Even if 90% of games carry no signal, R's relative error is about 15%, so a true R = 4 passes with probability about 0.96. Cost: 8.2 M passes, 1.9% of the full budget, plus training. [D, 7]

**I still dispute**

1. *"A frozen two-horizon head is the right student."* Test: explained share of head A against Codex's head, equal computing, the same 80,000 boards.
2. *"The reply table is not worth its cost."* Test: the same share with and without it; drop it below a 1-point lead.
3. *"The learning curve may be flat."* Test: explained share at 4 M positions: 5.4% if flat, 17.6% at exponent 0.345.
4. *"Choice on imagined turns is worth nothing extra."* Test: simulator playouts on rare moves, parent policy against one-turn-greedy policy, played against G9s.
