# Builder, round 1: do not loop; teach one turn, reply by reply

**Claim.** With our constants a turn loop buys nothing at turn 1, little later, and its lessons cost more. The best form I can support has no loop: a small "payoff table" head (our move × their reply → winning chance after one turn), trained on ~40 M positions with ONE simulated turn each. Expected gain small. CHECK n = section n of `builder-check.py`.

## Q1. Object and deficit

Points = 100 × winning chance.

```
h        hidden teams;  o = what our network is shown;  j = opponent's reply
μ        opponent mixture (S ½, P4 ½);  ω = dice;  π₀ = parent;  V₀ = parent's critic, 0..100
c_t(o,a) = E[ V₀(o_t) | o, first move a, then π₀ against μ ]
Δ(o,a,b) = E[ result | o,a ] - E[ result | o,b ]          what we want
```

**[T1]** c_t(·,a) is a function of o. So a loop adds no information; it can only change approximation, estimation or optimisation error.

- *Approximation*, general: not shown. 8 layers judge no better than 4, [M] `DEPTH-RESULT.md`.
- *Approximation*, local: our policy head never receives "their move j into the mon I switch to". Damage reaches the tokens as active / max / mean summaries, and as best-move mon pairs in the attention bias. [M] `model.py`, `_summary`, `pair_mlp`.
- *Estimation*: **yes**. 43.5% of the possible gain on training positions, 3.2% on new ones, with reliable labels. [M] `DISTILL2-RESULT.md`.
- *Wrong target*: **yes**, for rare moves: +0.95 against S, -2.93 against P4. [M] `RARE-LABELS.md`.

So: which form needs the fewest lessons?

## Q2. Is the loop necessary?

**[T2] Sharing is an empty constraint for few targets.** Linear model: features φ ∈ ℝᵈ, loop z_k = A z_(k-1), z₀ = φ, output C z_k ∈ ℝ^q. If qK ≤ d, then for generic heads Θ₁..Θ_K (each q×d) some (A, C) gives C Aᵏ = Θ_k for every k.
*Proof.* Choose C so that the qK rows of C, Θ₁, .., Θ_(K-1) are linearly independent. Define A on those rows by C ↦ Θ₁ ↦ Θ₂ ↦ .. ↦ Θ_K; extend arbitrarily. ∎

Hence both classes reach the same least-squares solution: sharing saves no label.
- Our numbers, d = 256: empty up to **q = 85 outputs at K = 3, q = 32 at K = 8**. [D; built explicitly, CHECK 3]
- The proposal's list (damage, faints, switches, Tera, winning chance) is probably under 85. [A; false for a full board]
- One looped block has 790,080 parameters, as many as three policy-sized heads. [D, CHECK 2]

**[T3] No sharing at turn 1 or 2.** Turn 1 forces the candidate a (kernel Pᵃ). Later turns follow the policy (kernel P^(π₀,μ)). So one operator is first reused at turn 3. ∎

**Where the loop's friends are right.** If the target is a full Markov state (q = d), sharing binds. With d = 32 and 400 paths the loop's error was 9 to 12 times below separate heads. [D, CHECK 4] But that looped matrix IS one regression on pooled one-turn transitions: a loop-free network that takes every visited board as a new position gets the same factor at turn 1. In our game the full state would be a belief over hidden teams, which nobody labels.

**What later turns are worth.** Perfect turn 1 already gives s = 5.75 of 7.14 and 0.74 of 1.18 points. [M] `ceiling.log`. So a flawless loop could add at most +24% for close decisions (linear in s) and +59% for rare moves.

**Rival: more direct labels.** Learning curve: share ∝ N_eff^p, N_eff = N/(1+ρ/K). Fact 5 gives p = ln(5.37/3.33)/ln 4 = **0.345**. [D] Let one position with ~9 legal moves cost 11 forward passes at turn 1, and 2 + 9·36 = 326 when played to the end. [A: 18 turns left on average]
- Explained variance at equal computing, direct / one-turn = 0.52 (true variance 110, the part S and G9s agree on) to 0.80 (169, against S). [D, CHECK 5] One-turn lessons win by 1.25 to 1.9 times. If p < 0.2, direct labels win.
- Half of the perfect gain on rare moves needs r² = 0.585, about **1,000 times** the data of fact 5. [D; extrapolated] Rare moves belong to the search.

## Q3. Error and number of loops

**[T4]** Let each learnt turn kernel be within ε of the true one in total variation, for every state. Then after K turns the laws differ by at most Kε, and the predicted winning chance by at most 100·K·ε points.
*Proof.* P̂ᴷ - Pᴷ = Σ_k P̂ᵏ(P̂ - P)P^(K-1-k), and kernels do not expand total variation. ∎
One point at K = 4 needs ε ≤ 0.0025, which Pinsker guarantees only from KL ≤ 2ε² = 1.25·10⁻⁵ nats a turn. **Vacuous for us.**

**Distribution, not point.** E[V₀(o₁)] ≠ V₀(E[o₁]): a 50% knock-out with values 80 and 20 is worth 50, while "half health" may be worth 60. [illustration] A loop must carry the law of the next board. **[T5]** For one turn, choosing by winning chance needs only the mean of V₀(o₁), so predicting this number loses nothing.

**Usable error law.** Suppose loop k explains the share r^(2k) of the k-th increment of s_t². [A] Gain for close decisions relative to K = 1 [D, CHECK 6]:

| share per loop r² | K = 2 | K = 4 |
|---|---|---|
| 0.2 | +2.4% | +2.7% |
| 0.8 | +9.4% | +15.4% |

**Best label horizon.** From `ceiling.log`, one world's noise variance is 84.5 points² at turn 1, 208 at turn 2, 453 at turn 4: ρ = 1.57, 3.66, 7.66. Explained variance at fixed computing with p = 0.345: turn 1 = 1, turn 2 = 0.73, turn 4 = 0.53, turn 8 = 0.35. Turn 2 wins only if p < 0.141, turn 4 only if p < 0.132. Measured: 0.345 (fact 5) and 0.504 (fact 4). [D, CHECK 5] **So K = 1.**

**What fact 8 implies.** [D, CHECK 1] Share of the perfect gain kept:

| r² | rare (m = -4.37, s = 5.75) | close (m = 0) |
|---|---|---|
| 0.05 | 0.0% | 22% |
| 0.143 | 2.4% | 38% |
| 0.30 | 16% | 55% |

*Against my own side.* If all gain lay at m = 0, the r² ≈ 8.5% expected at DISTILL2's size would have captured 29%, not 3.2%. The level fits an effective margin of -m/s = 0.47, so "close decisions are easy" is refuted. At one sixth of the data it predicts 0.5%, measured 1.3%: rough. [D, CHECK 9]

## Q4. Architecture: parent + payoff table, no loop

Trunk unchanged; x ∈ [B,21,256] is its normalised output. 14 candidates: 6 switches, 4 moves, 4 Tera moves.

```
X   [B,14,256]  = x[:,1:7], x[:,13:21]
Y   [B,J,256]   rows: x[:,7:13]; aux_opp_unseen; W·mvec(their active, slot) for k slots;
                the same + e_tera; one learned row "no reply".   J = 8+2k ≤ 28,  W: 128→256
g   [B,32]      = G·[field; our active; their active]             G: 768→32
α_a = P X_a ,   η_j = Q Y_j                                       P, Q: 256→32
D1(a,j) [4]     move_vs[our active, a, target]; target = mon j if j is a switch, else their active;
                Tera moves use active_tera_vs; zeros if a is a switch or j is unseen / no reply
D2(j,a) [4]     move_vs[their active, j, target]; target = mon a if a is a switch, else our active;
                zeros if j is not a move
f(a,j)          = [α_a, η_j, α_a⊙η_j, g, D1, D2, a is switch, j is switch]      138 numbers
u(a,j)          = 10 · MLP(138→64→GELU→1), last layer zero                      points
p(j|o,e)        = softmax( aux_opp logit_j + ⟨E_e, η_j⟩ ),  E ∈ [2,32], zero at start
c(a)            = Σ_e ½ Σ_j p(j|o,e) u(a,j)
ℓ'(a)           = ℓ(a) + β · ( c(a) - Σ_b π₀(b) c(b) ) / 100                    ℓ = old policy logit
```

- Illegal a and impossible j are masked as now. If the opponent does not act, p("no reply") = 1. In the last line π₀ = softmax(ℓ), no gradient.
- *Carried:* nothing. *Marginalised:* replies explicitly; hidden teams and dice by regression. *Opponent type:* only in p(j|o,e). *Bottleneck:* the lesson reaches the choice only through c. *Start:* u = 0, so ℓ' = ℓ exactly. [T]
- *Cost:* about 83,000 parameters (1.4%). 3.7 M multiply-adds against 33.9 M in the trunk: **≤ 11%** more a pass, also inside the 64 × 8 playouts. [D, CHECK 7]

**[T6] Simultaneity.** Both sides choose unseen, so P(j|o,a) = P(j|o), and any term in j alone cancels in the choice. ∎ Choices inside a turn (replacements, pivot moves) break this; they stay inside u's average.

**[T7]** At fixed (h, a, j) the one-turn law is the simulator's, whoever the opponent is. ∎ u(o,a,j) still depends on μ through the belief about h given j. That this is small is [A]; falsified if u, trained on S games, loses over a quarter of its r² on P4 games with j given.

## Q5. Losses and data

**Label.** Play ordinary games π₀ against μ. At each decision keep the game's own h, actual reply j and dice seed, and replay this turn for every legal a: y_a = V₀(o₁ᵃ); 0 or 100 if the game ends. V₀ sees our information only.

**[T8]** E[y_a | o] = c₁(o,a). *Proof.* In real games (h, j) given o already has the true posterior under μ, and by T6 replacing a leaves it unchanged. ∎ No team sampler is needed.

**[T9]** Var(y_a - y_b | o) = E_j Var(· | o,j) + Var_j(u(o,a,j) - u(o,b,j)). The table regresses on (o,j), so the second term becomes signal. ∎ Its size is unmeasured.

```
ȳ  = Σ_b π₀(b) y_b ,   ū_j = Σ_b π₀(b) u(b,j) ,   w_a = ½ π₀(a) + ½ / (number of legal moves)
L  = Σ_a w_a [ (y_a - ȳ) - (u(a,j) - ū_j) ]² / 84.5
   + 1.0 · ( -log p(j | o, e) )
   + 1.0 · KL( frozen π₀ ‖ softmax ℓ )
   + 0.1 · ( win_logit - frozen win_logit )²
```

Squared error is proper for means, log loss for distributions. [T, standard]

**How many worlds?** K* = √(ρ·c₀/c₁) = √(1.57 · 2/9) ≈ 0.6, so one world a position. [D] DISTILL2 spent 210,637 × 32 worlds × 4 turns × ~9 moves × 2 passes ≈ 485 M passes. That buys **44 M positions** at 11 passes each; I choose 40 M.

**Training.** Whole network (head plus last block: 1.6% against 3.2%, [M]). AdamW, trunk 3·10⁻⁵, head 10⁻³, cosine to zero, batch 4,096, 9,766 steps, **one pass**, shuffle buffer 2 M rows. Choose β ∈ {0, 2, 5, 10, 20} on new games by Σ_a (π'(a) - π₀(a)) y_a, unbiased by T8.
*Memorising:* no row is seen twice. Rows of one game still correlate, the trap in `DEPTH-RESULT.md`; only new games count.

**Is this what PPO already did?** Partly. A calibrated critic is a martingale, so its steps have variance ≤ 2,500 / 36.7 = 68 points² a turn (36.7 decisions a player if DEPTH's 73.4 positions a game count both sides, [A]). An unpaired difference has about 136, a paired one 84.5 (rare pairs). **Pairing buys only about 1.6 times.** [D, CHECK 8] Hence my low forecast.

## Q6. Forecast

**Per decision to per game.** [T, performance difference lemma] J(π') - J(π₀) = E over games of π' Σ_t Σ_a π'(a|o_t) A(o_t,a). First order uses the games of π₀ instead. That overstates: 8 turns over one was +10.78 at first order, +6.95 in matches, ratio 0.64. [M, D; intervals wide] So I use match ceilings: perfect one-turn knowledge is worth +8.3 against the parent and +5.56 [1.98, 9.13] against Foul Play. [M]

**Simulation inputs** [A, CHECK 9b]: p ~ N(0.345, 0.10), but 15% chance of p = 0; ρ 1.57 to 10; up to 3-fold loss from correlated rows; anchors of facts 4 and 5 ± 40%; damage to the parent -0.2 ± 0.6 points; share surviving inside the search triangular (0, 0.2, 0.6), because 8 → 16 turns added only +0.5 [D].

| | median | 80% interval | P(> 0) | P(≥ 2) |
|---|---|---|---|---|
| (a) share of the true rare-move difference, % | 8.3 | 1.9 to 18 | - | - |
| (b) raw against parent, points a game | +1.5 | 0.0 to 3.7 | 0.90 | 0.37 |
| (c) raw against Foul Play | +0.9 | -0.3 to 2.6 | 0.83 | 0.19 |
| (d) live search against Foul Play | +0.2 | -0.5 to 1.0 | 0.65 | 0.01 |

(a) = r² · 5.75² / 110. Direct labels reach 5.4% today and the parent knows about 0.143 · 0.55 = 8%: no visible progress on rare moves. **For the live bot I expect almost nothing.**

## Q7. Kill test

Central claim: *one-turn consequences can be learnt from the position at a rate p ≥ 0.2, and a loop does not learn them better.*

Four arms, one parent:
- **P**: this design, 4 M positions (44 M passes).
- **D**: same labels, one output per move, no reply table.
- **L**: one new block looped 3 times with targets c₁, c₂, c₃, label computing equal to P (47 passes a position, 0.94 M positions).
- **L+**: the same loop with 4 M positions.

*Test:* 80,000 new games, one rare pair each (selected as in RARE), opponent G9s, never trained on. *Number:* r², squared correlation of predicted and true c₁ difference, label noise divided out (1+ρ ≤ 2.57).

| true p | 0 | 0.1 | 0.2 | 0.345 |
|---|---|---|---|---|
| r² at 4 M | 5.4% | 7.6% | 10.7% | 17.6% |

Standard error at most 0.45 points of share. [D, CHECK 10 halved for four times the rows]

Fixed rule:
1. P below **10%**: the claim is dead. Pass probability: < 0.001 at p = 0.1, about 0.97 at p = 0.2.
2. L or L+ above P by **2 points** of share with the 95% interval above 0: "no loop" is dead. Standard error of the difference ≤ 0.64: a true lead of 3 is found with probability about 0.94.
3. D within 1 point of P: drop the table, keep the labels.

Only then 40 M positions and a match: 4,356 pairs give 80% power at +1.5 points. [D]

## Weakest steps

1. The curve with p = 0.345 spans a factor 4 in data; I extend it about 300-fold in effective lessons, and from direct labels to one-turn labels.
2. T2 is linear; carrying it over to a transformer is [A].
3. The share surviving inside the search is a guess.
4. Outside evidence partly disagrees: step targets plus a bottleneck beat action-only training 60% to 49% on [puzzles](https://arxiv.org/abs/2612.15943) [C]; [look-ahead as a lesson only](https://arxiv.org/abs/2611.37965) did not match look-ahead as an input [C].
