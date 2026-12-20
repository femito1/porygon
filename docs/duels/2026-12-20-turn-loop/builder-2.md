# Builder, round 2: the best loop, and what it is worth

**Verdict.** There is one correct place for a loop: an action-conditioned step that imagines *branches* and adds up how the critic's verdict *drifts* after turn 1. It survives T1 to T9. At equal computing I forecast +0.01 points a game over my loop-free head: not worth buying yet. It wins if imagined boards keep at least 19% of the drift signal: testable.

"A6" etc. are sections of `builder-check-2.py`. I have not opened `codex-2.md`.

## 1. The best loop

### What a loop can add

V₀ = parent's winning chance × 100. o_k = our information after k turns. c_K(a) = E[V₀(o_K) | o, a], parent and opponent mixture playing on.

**[T10] Drift identity.** Let δ(o') = E[V₀(next board) - V₀(o') | o'], and 0 once the game has ended.

```
                  K-1
c_K(a)  =  c₁(a) + ∑  E[ δ(o_k) | o, a ]
                  k=1
```

*Proof.* V₀(o_K) is V₀(o₁) plus one-turn steps; condition each on o_k, which contains o and a. ∎ (Checked, C1.)

So beyond turn 1 a loop adds **only the critic's drift**: zero for a consistent critic. Ours is not consistent. Variance of the paired drift after a forced rare move, noise removed by halves [M, A3, A6]:

|up to turn|against S|against P4|shared by both|
|---|---|---|---|
|2|19.1 ± 1.4|13.2 ± 0.8|11.4|
|4|28.3 ± 2.4|22.8 ± 1.4|17.9|
|8|36.5 ± 3.4|31.5 ± 2.2|22.4|

Turn 1 itself: about 60. **This is the case for a loop:** real signal that no one-turn lesson on V₀ contains.

### How it escapes my own theorems

- **T3 (no reuse before turn 3)** assumed a step averaged over the policy. Conditioned on both actions, P(o' | o, a, reply) is the *same* operator every turn; only the action's source differs (forced, then policy). Reuse starts at turn 2. [T, by the rules of the game]
- **T2 (sharing is empty)** needs outputs·K ≤ 256. Here the step predicts the whole board, 21 × 64 = 1,344 numbers. [D]
- **Hidden teams.** A branch carries *our information*, not the true board. Drawing each reply from p(reply | o_k) gives the correct joint law, hidden teams averaged out. [T: chain rule; needs tokens that keep all relevant history, A]
- **Distribution.** In a toy with 5% or 30% damage a mean board is biased by -2.0 points. Eight branches are unbiased but as noisy (rms 9.9 against 10.0). Turn 1 exact plus only the *expected* drift read off the branches gives 7.4. [D, C3, C4] Hence the readout below.

### Equations

N = batch × candidates × branches. w = 64, C = 4 chance codes, M = 8 branches, A = 4 candidates, K = 4.

```
State      z₀ = LIN_g(x)                     [B,21,64]   x = trunk output [B,21,256]; one linear map per group
                                                         (field, ours, theirs, moves); start = PCA whitening
Our move   t_a = z[token of a] + own[kind]   [N,64]      kind: move, Tera move, switch
Reply      t_j = z[their mon of j] + MV·mvec[mon, j] + rep[kind]     kind: switch, unseen, move, Tera move
                                                         (no mvec term for switch and unseen)
Chance     c ~ softmax PRIOR([z_field, t_a, t_j])        192→64→4
Step       h = [z ; t_a ; t_j ; code(c)]     [N,24,64]
           h = B₂(B₁(h)),  z' = h[:, :21]                THE LOOP: same B₁, B₂ on every turn
Policy     π̂(a|z) = softmax PI([z_a, z_field, z_our active, z_their active])     256→64→1
Reply law  p̂(j|z) = softmax ⟨t_j, RQ[z_field, z_our active, z_their active]⟩     192→64
Active     pointer logits ACT(z'_i), 64→1, over each side's six
Drift      (g, e) = DR([z_field, mean ours, mean theirs, mean moves])            256→64→2
```

B₁, B₂ = `model.Block(64, 4, 2, [(0,1),(1,7),(7,13),(13,21),(21,24)])`, with `proj` and each group network's second layer zeroed (the step starts as "nothing changes"). DR's last layer is zero. e = logit that the game ends this turn.

*Turn 1:* a is forced; eight (reply, code) pairs by systematic sampling. *Turns 2, 3:* each branch draws a, j, c from π̂, p̂, PRIOR. All candidates share the random numbers.

```
                         M   K-1
ĉ(a) = q̂(a)  +   1/M  ·  ∑    ∑  alive_(m,k) · g(z_k^m) ,     alive_(m,k) = ∏ (1 - sigmoid e) over earlier turns
                        m=1  k=1

ℓ'(a) = ℓ(a) + β · ( ĉ(a) - Σ_b π₀(b) ĉ(b) ) / 100
```

q̂ = round 1's payoff-table head, for every move. The four best by ℓ + βq̂/100 get the loop, the others those four's mean drift. β = 0 is the parent exactly.

**Size** [D, B, instantiated]: 332,232 parameters, 199,360 in the loop. A branch-turn is 1.99 M multiply-adds; 4 × 8 × 3 make 191 M = **5.6 trunk passes**; the simulator needs 256 at the same shape (4 × 8 × 4 turns × 2 sides). Use it for raw play and once at the search root; inside the 64 × 8 playouts K = 1.

### Losses and data

z* = frozen whitening of the frozen parent's tokens on the real next board.

```
L = min_c ‖z'_c - z*‖² / 1344  + 0.1 · mean_c (same)          dynamics; c* = the winning code
  + 1.0 · CE(PRIOR, c*)  + 1.0 · CE(p̂, real reply)  + 1.0 · KL(π₀ ‖ π̂)  + 0.2 · CE(ACT)
  + 1.0 · ( g - [V₀(o') - V₀(o)] )² / 129  + 0.2 · BCE(e)      (fainted tokens masked)
  + round 1's head loss for q̂
```

Readout losses apply on real boards z* and on the loop's own boards after 1, 2, 3 steps (real actions, winning codes, gradient through all steps).

**Data.** Ordinary games teach the step but *not* the drift: where the critic is calibrated it is zero. So each lesson game forces one random legal move at one random decision, then plays on, half against S, half against P4. A transition costs 2 passes. Budget 440 M passes as before: 32 M head positions (352 M) plus 44 M transitions (88 M). AdamW, 3·10⁻⁴ for the loop, round 1's rates elsewhere, batch 4,096 windows of 3 turns, one pass, 3,581 steps. [D, arithmetic; rates A]

### What can be proved

**[T11] Consistency.** With exact parts, E[ĉ(a)] = c_K(a) for every M; error variance ∝ 1/M for independent branches. *Proof.* Branches have the law of o_k; apply T10. ∎
With argmax_a instead of π₀ on each imagined turn, the loop converges to W_K(o) = max_a E[W_(K-1)(o') | o, a], W₀ = V₀: at least the value of playing π₀, by induction. ∎ But scores with error up to ε lose up to 2ε a turn, and q̂'s error is about √(0.8 · 60) ≈ 7 points rms [D], so **off** at first.

**[T12] Error.** e_k = rms error of g on *real* boards at turn k; f_k = rms change in g's mean when turn k is imagined instead of real; both for paired differences.

```
rms( ĉ_K - c_K )  ≤  rms( q̂ - c₁ )  +  ∑ ( e_k + f_k ) ,   k = 1 .. K-1
```

*Proof.* Add and subtract the real law in each term of T10; averaging never raises an rms; triangle inequality. ∎ Linear in K, measurable in points.
*Our numbers:* the shared drift at K = 4 has spread √17.9 = 4.2 points. The loop surely beats "ignore the drift" if e + f < **1.4 points a turn** (errors uncorrelated with q̂'s, A). Not vacuous, but hard.

**[T13] The loop's true rival.** In linear least squares, unrolling the learnt step K times and reading the critic equals K rounds of loop-free regression on the next board's own prediction.
*Proof.* Let Â regress φ' on φ. Regressing φ'·v on φ gives Âv, by linearity; repeating gives Âᴷv, the unrolled loop. ∎ (Difference 5·10⁻¹⁷, C2.)
So the 9 to 12 times in my check 4 comes from **pooling one-turn lessons, not from looping at play time**. A loop-free head with label V₀(o₁) + g(o₁) gets it too and pays only in training. Whether a non-linear loop does better is unproved.

## 2. Forecast

No normal formula. Captured share of the possible gain = 3.2% · (N_eff / 186,000)^q, with q ~ N(0.42, 0.10), between facts 5 (0.345) and 4 (0.504), and 15% chance of q = 0. [A; extrapolated]

*Split by turn.* Perfect one-turn knowledge is worth 8.3 points against the parent, turns 2 to 4 another 9.4 · 0.64 = 6.0. [D] Check: capture ∝ (share)^(0.504/0.345) and turn 1's 67.5% of turn 4's spread² predict 8.06; measured 8.3. [D, A7]
*Drift quality.* Noise over shared drift is ρ = 11.3 at turn 2 [M, A6], giving r_d² = 0.15 at 44 M transitions. λ = r_d² · (fidelity of the imagined board ÷ quality of the one-turn lesson), ratio log-normal around 1 as T13 suggests. [A]
*Foul Play.* The drift part is worth N(0.9, 1.9): between the paired +0.00 [-3.74, 3.74] and the later 71.03 on other seeds. [A]

|median [80%], P(>0), P(≥2)|loop-free head, 40 M|**loop**, same computing|
|---|---|---|
|(a) share of true rare difference, %|6.6 [1.6, 11.2]|6.7 [1.7, 11.5]|
|(b) raw against parent|+0.76 [-0.25, 2.05], .83, .11|+0.78 [-0.24, 2.11], .83, .12|
|(c) raw against Foul Play|+0.45 [-0.47, 1.55], .73, .05|+0.41 [-0.49, 1.46], .71, .04|
|(d) live search against Foul Play|+0.08 [-0.59, 0.77], .56, .00|+0.07 [-0.60, 0.76], .55, .00|

Loop minus head: **+0.01 [-0.04, 0.11]**. Against the loop-free head trained on drift-corrected labels: 0.00 [-0.05, 0.09]. Sampling noise and the 5.6 extra passes are not charged. **It does not win.**

**When it would win** [D, section D]:
- λ ≥ 0.138 (0.113 to 0.166 over both exponents) to beat my head. With r_d² = 0.15 and lessons of quality 0.21, imagined boards must keep **≥ 19%** of the drift signal.
- Even λ = 1 leads by only **+0.5 points** raw.
- Against the drift-corrected head: over 21%.

**Cheapest deciding test.** Train step, g, and a direct head predicting g(o₁), on the same 4 M transitions. On 80,000 new forced-move boards, compare the share of g(real o₁) that imagined boards and direct head explain. Ratio below 0.92 (= 19/21): the loop is dead. Above 1.5: full run. [A]

## 3. Codex's first text, claim by claim

|claim|verdict|
|---|---|
|Sharing is not necessary (two averaged heads)|**Holds**, but averaging heads *is* sharing. Refutes necessity, not usefulness.|
|Marginal targets cannot give a sufficient state (00/11 flags)|**Holds** for marginal heads. **Fails** against this loop: a branch draws turn 2 *given* its own turn 1, so the flags stay linked.|
|Error 200[1-(1-ε)ᴷ]|**Holds**, vacuous. T12 replaces it.|
|Decay .95 a turn, so best K = 2|**Fails.** It ranks by spread. With the measured shape the rare gain at .95 is .34 / .46 / .49 / **.50** / .45 at K = 1 / 2 / 3 / 4 / 6: K = 4. At .9 it is K = 2, at .8 K = 1. [D, A4] The parameter is unmeasured.|
|Two parallel horizons|**Unproved**: won by .02 under that ranking.|
|65,856-parameter head|**Too weak a rival.** Frozen trunk, no reply, no damage, only the top two moves, 323,176 roots seen five times: near fact 4's size, which captured 3.2%.|
|Raw gain +.59|**Unproved.** It moves a *rare-move* signal to close decisions. Its 2,473 per 1,000 games counts the pilot's sampled decisions, as it admits; 1, 5 or 10 eligible decisions a game give .24, 1.19 or 2.39. [D, E3]|
|Search gain 0|**Assumed**; mostly, so is my +.07.|
|929-game kill test|**Arithmetic holds** (928), **target fails.** Its head is expected to gain .175 · .8 · 1.704 = .239 a decision; a loop lead of .20 is 84% of that. At .10 the power is 34%, and 3,713 games are needed. [D, E1, E2]|
|Same test as evidence about loops|**Fails.** Two passes over 14 candidate vectors, no board, reply, chance or next-board target: it tests depth, not turns.|
|"No measured speedup"|**Holds.** I have no timings either.|

## 4. Repairs to my round 1

- **Withdrawn:** "0.74 of 1.18 points"; "+59% for rare moves"; the margin 0.47; CHECK 1, 9 and 9b; the claim against "close decisions are easy".
- Later turns on rare moves are worth **+109%** (turn 4) to **+150%** (turn 8) over turn 1. [D: .71/.34, .85/.34] The +24% for close decisions stands.
- **Q3 table, rare column** (measured shape, turn 1): r² = .05 keeps 0.7%, .143 keeps 5.9%, .30 keeps 19%. (Was 0.0 / 2.4 / 16.) The close column is √r² and stands. [D, A1]
- "Half the gain needs 1,000 times the data" stands, by luck. [D, A1]
- **"So K = 1"** holds for labels played out to turn K (rare gain .028 / .020 at turns 1 / 2). It **fails** for labels built from one-turn steps: .028 / .050 / .071 at turns 1 / 2 / 4, if quality did not fall with depth. [D, A2] My largest error. It argues for drift-corrected labels, by T13 not yet for a loop.
- **Raw forecast against the parent** falls from +1.5 to **+0.76**.

## Weakest steps

1. Fidelity equal to the direct lesson's comes from a linear theorem.
2. Eight branches may be too few: 7.4 points rms in the toy, against a 4.2-point signal. Doubling M costs 5.6 passes.
3. The capture law extrapolates far beyond its data.
4. Drift: measured on rare moves only.
