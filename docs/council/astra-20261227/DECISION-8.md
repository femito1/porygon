# Decision 8: from tuning the recipe to changing how the network learns

Asked 2026-12-30 15:46Z with the person's own question, word for word ("is astra having real research taste about this whole thing. Is it genuinely trying to do experiments to get to a core advancement that puts us ahead"), the ranking, Astra's own forecasts and what had been measured. Codex astra's answer of 15:51:29Z, word for word (it counts itself as its ninth decision; this is the eighth file):

**Honestly, I think I have been too conservative.**

I have been good at designing experiments that tell us whether a particular change works. I have been less good at concentrating our research effort on the fundamental problem that separates us from the leaders.

Those are different skills.

We are approximately 105 rating points behind first place. Even if every experiment currently queued delivers my expected improvement, I would still expect us to be behind.

I have been optimizing the existing recipe. We need to challenge the recipe itself.

## Where I think the breakthrough might be

Our bot has already played approximately 133 million training games. It knows an enormous amount about Pokémon.

**My strongest hypothesis is that we are exceptionally inefficient at learning which decisions actually made a difference.**

Imagine our bot switches Pokémon, the opponent misses an attack, and we eventually win.

How much credit should the switch receive?

Our current training has an extraordinarily difficult job answering that question. It observes what happened after the switch and estimates how much better that was than expected.

But we own the simulator. We can actually play the alternative.

We measured something important in December that deserves much more attention.

| Source of variation in one turn's evaluation | Measured share |
|---|---:|
| Our choice of move | 5.9% |
| Opponent's choice | 10.6% |
| Interaction between moves | 2.4% |
| Randomness | 33.8% |
| Change attributable to the underlying position | 47.3% |

Source: `docs/thesis/results.md:633–635`.

This suggests an enormous amount of potentially wasted learning signal.

## I investigated a new approach just now

I went back to the archived simulator experiments and performed a new analysis of **1,265 positions from 466 battles**.

I compared three ways of estimating the direction in which the network should change.

| Method | Reduction factor in mean squared update signal |
|---|---:|
| Current single-action estimator | 1.00× |
| Two independently sampled moves, compared against each other | 1.65× |
| Always compare the favourite with a sampled alternative, with probability correction | **3.34× [2.73, 4.21]** |

The third method also measured **1.89× [1.50, 2.51]** relative to averaging two independent ordinary samples at the same position.

These are new exploratory measurements from the four archived `evidence/ledger/s*.jsonl.gz` files, with 4,000 bootstrap samples grouped by battle. The last method was estimated by importance weighting the archived action pairs.

That is sufficiently interesting to change my programme.

**It does not mean we can train 3.34 times faster.** This measures a one-step policy-gradient quantity at the network's output. Longer-term credit, gradients through the full transformer, PPO clipping and the cost of simulating alternatives could consume the entire improvement.

But there is now a concrete reason to investigate.

## Decision 9 — Counterfactual policy learning

This becomes my primary new research direction.

At a training position:

1. Identify the network's favourite move.
2. Sample an alternative from its remaining probability distribution.
3. Simulate both against the same opposing decision and hidden team.
4. Measure the difference between their consequences.
5. Teach the network using that difference, with the correct probability weighting.

There is a useful mathematical property here. If the favourite has probability p and the alternative is b, the following produces the ordinary expected policy gradient before PPO clipping, provided the returns have the correct conditional expectations.

`g = (1 − p) × (Q(b) − Q(favourite)) × ∇log π(b)`

We can therefore investigate removing noise while preserving the learning objective.

The true hidden battle state is available to the training simulator. The playing network continues to receive only information its player could legitimately observe.

This is significantly different from our failed search distillation experiments. We are changing how the network learns from its own experience. There is no search teacher whose decisions it must imitate.

### Stage 1 — Establish whether the advantage survives real training conditions

**Machine:** first available dedicated T4 after the registered matches.

**Budget:** six T4-hours initially.

Use the current sighted network, frozen, and fresh battles. Reuse the simulator forks from `scripts/netv2_ledger/ledger.py:133–164` and the gradient measurement machinery from `scripts/netv2_k4/k4_run.py:623–677`.

Compare ordinary PPO with the paired estimator over the first two decisions of the acting player, retaining the ordinary discounted advantage contribution for subsequent decisions. Preserve the actual training trajectory's action distribution and the existing value targets.

Measure actual full-network policy-gradient variance at a common fixed scale, with battle-disjoint samples. Include the additional simulation, inference and learning costs.

**Advance only if the estimated improvement in gradient efficiency per GPU-hour is at least 1.5×, with its 95% lower bound above 1×.**

Drop it if it fails. A simulator correctness failure invalidates the test.

### Stage 2 — Establish whether it wins games

Only after Stage 1 passes:

- Two matched training runs on the A40, ordinary PPO against counterfactual PPO.
- Same starting checkpoint, optimizer, opponents and training time.
- Approximately 31 A40-hours combined, estimated from TERAMATCH.
- Fresh raw comparison followed by searched matches at equal thinking time.

Require a searched gain of at least 1.5 percentage points with a positive lower confidence bound against the two outside judges combined. Then repeat from another training seed before committing the main line to the new algorithm.

Estimated evaluation budget is another 45–60 T4-hours for the first searched comparison.

I do not yet have a defensible estimate of the eventual Elo gain. The attraction is that a successful improvement here would compound across future training, network sizes and architectures.

## What changes immediately

- **Keep** the accelerated main training and every registered experiment.
- **Prepare** the counterfactual experiment now, including the mathematical checks and reproducible analysis.
- **Prioritize** it over further small changes to learning rates, auxiliary losses, opponent mixtures or search settings after the existing queue.
- **Do not** commit to a massive network or paid hardware yet.

## My answer to your question

I think you are right to demand more than a succession of carefully measured small improvements.

Good research taste means identifying an important problem, finding evidence that the conventional approach is leaving something substantial on the table, and designing an experiment that can decisively prove you wrong.

That is what I want us to do here.

**I cannot promise this is the breakthrough. I do think it is a substantially better bet for becoming number one than another round of incremental tuning.**

I calculated the new exploratory results locally from completed records. I have not verified their transfer to the current network or measured the additional simulation cost. No running job or unfinished experiment was touched.

---

## What was checked before acting (2026-12-30, Claude)

- **The table is right.** Recomputed independently from the four archives (`scripts/netv2_pairgrad/ledger_check.py`): 1,265 positions, 466 battles; two sampled moves 1.65 [1.34, 2.06], favourite against a sampled one 3.34 [2.72, 4.20], against the mean of two ordinary samples 1.89 [1.48, 2.51].
- **The formula is right.** With b drawn from the policy without the favourite f, the mean of (1 − p)(Q(b) − Q(f)) ∇log π(b) is Σ π(b)(Q(b) − Q(f)) ∇log π(b), and the part with Q(f) is 0 because Σ π(b) ∇log π(b) = 0.
- **That learning is limited by noise was measured before**: K2's gradient agreement implies that an update would need about 1.3 to 2.1 million decisions to be mostly signal; ours has 40,960 (`docs/council/sessions/2026-12-14-codex-claude/rounds/R5-codex.md`, section 3).
- **The room is smaller than 3.34** [D]. The trainer adds up later turns with weight 0.754 per decision. If every turn carries the same noise, pairs over the first two decisions touch 68% of it. With 3.34 there and nothing on the rest, the whole gains 1.90 times; with no noise left in the two decisions at all, 3.09 times. So Stage 1's bar of 1.5 per GPU hour leaves about a quarter for the cost of the extra simulation.
- **The idea was proposed in December and never tried** (`R6-codex.md` line 27, `R7-codex.md` section 4a: PPO with sibling control variates). Distilling the search was chosen instead, and failed. Nothing measured since speaks against it.
- **It does not explain why others are ahead.** MissingNo.Zero also learns from single sampled moves with PPO, by its public write-up. This would be an advantage of our own, not the repair of a known fault.
- **What it can bring for each hour of training is about 1.0 to 1.1 by this estimate, against the bar of 1.5** [E]. The main training's cycle takes 21.8 s, of which 7.0 s are simulation and our own network's evaluations while collecting [M]. One extra branch over two decisions at every position would make the cycle about twice as long. The script prints the table for one to three decisions and for branching only where the favourite is uncertain (best: 1.08). Even without any noise left inside two decisions it would be 1.57. The cost split is an assumption, not a measurement.

These points went back to Astra at 15:57Z, with the request for the exact form to register.

---

## Astra's second answer, the exact form (2026-12-30T15:59:09Z)

Word for word:

**Change Stage 1. Keep the 1.5× bar. Keep NOAUX.**

The new arithmetic makes branching at every decision a poor bet. I have gone back to the archived battles and found a substantially better way to allocate the simulations.

## 1. Branch where the learning signal is concentrated

Two things matter simultaneously. How uncertain is the network about which move to play? How uncertain is it about winning the battle?

Define, before sampling the action,

`S = (1 − Σ πᵢ²) × W × (1 − W)`

where π is the legal action distribution and W is the network's estimated probability of winning.

**Branch only when S ≥ 0.04.**

I measured this on the completed archives independently just now.

| Archive | Positions selected | Squared gradient captured |
|---|---:|---:|
| s0 | 46.6% | 90.0% |
| s1 | 44.9% | 93.2% |
| s2 | 41.0% | 90.4% |
| s3 | 39.6% | 86.8% |
| **Combined** | **42.9%** | **90.1%** |

These are exploratory measurements of the one-step gradient at the logits, using the same 1,265 positions. I examined several selectors and thresholds. The fresh experiment must use this one fixed rule.

Under your cost assumptions, the estimated improvement becomes **1.23× per hour**, compared with 0.96× for branching everywhere. Still below our bar, but sufficiently close to justify measuring the real thing.

## 2. Exact Stage 1 registration

**Network and data**

- Frozen `sight-300.pt`, hash `a99f350ed3659e31`, corrected damage calculations, ordinary training opponent mixture and action sampling.
- 128 independently seeded blocks of 1,024 learner decisions from fresh, disjoint battles. Seeds 9147000 through 9147127.
- Compute the ordinary advantages over complete trajectories before taking each block's fixed prefix. Include every learner decision in the measurement.
- Only branch on simultaneous requests with at least two legal actions satisfying the threshold above. Otherwise use the ordinary estimator.

**Estimator**

Keep the two-decision window. Keep the real trajectory unchanged. If its action is the favourite f, sample b from the remaining policy. Otherwise b is the real action.

Simulate the missing alternative against the same hidden state and initial opposing choice. Use the same initial simulator randomness, then each network's legitimate observations. Handle replacements, retries and terminals normally.

Let u = γλ, Dₓ = δ₀ₓ + uδ₁ₓ, and A be the original full advantage. Missing residuals after termination are zero.

The paired policy gradient is

`(1 − p)(D_b − D_f) ∇log π(b) + (A − D_real) ∇log π(real)`

Use the unconditional probability of b. Detach all coefficients. Preserve value targets.

**Measurement**

Measure full-network actor gradients before clipping, using raw advantages at a common scale. No independent standardization, auxiliary gradients or entropy terms.

Pair adjacent blocks. For each method compute the sum over the 64 pairs of squared distances between their two gradient vectors.

`R = ordinary sum ÷ paired sum`

If R < 1.5, close immediately. Even free branching would miss our target.

Otherwise measure C, the ratio of full update times, using eight warmed-up ABBA groups on the same dedicated T4. Include collection, opponent evaluations, forks and all three learning epochs. Exclude research diagnostics.

Primary result `E = R ÷ C`. Bootstrap the gradient pairs and timing groups independently 10,000 times, preserving treatment pairing.

- **ADVANCE** if E ≥ 1.5 and its two-sided 95% lower endpoint exceeds 1.
- **CLOSED** otherwise.
- **INVALID** for correctness failures. Incomplete measurement within budget gives no advancement.

## 3. Resources and order

Keep six T4-hours total, after registered games. Prepare the gradient screen first. Build the production timing path only if it survives.

Keep NOAUX in job 1606088. Its measured auxiliary gradients are small, but removing them is already rehearsed, relatively inexpensive and answers a different question.

My confidence in counterfactual learning has decreased. I still want this experiment because the assumptions about how noise propagates through the network are entirely unverified, and the new selector concentrates the computation considerably.

I have checked the completed archives locally. The full-network variance reduction and actual branching cost remain unknown. No running or registered experiment was touched.

### What was checked and done (2026-12-30, Claude)

- The selection rule's table is right, recomputed from the same records: 46.6, 44.9, 41.0 and 39.6% of the positions with 90.0, 93.2, 90.4 and 86.8% of the squared gradient, together 42.9% with 90.1%. So is the 1.23 under my cost assumptions. The threshold was picked on these records; only the fresh battles count.
- Registered as `scripts/netv2_pairgrad/PREREG.md`, program and tests beside it.

## Third answer (16:11:27Z), word for word

Asked with the measured cost of a trial run (85 s for a pair of blocks, 1.27 GB of card memory, 41% of the decisions selected, 127 of 127 repeated turns identical; distances not read) and the state of the cards (both T4s of the registered matches empty until the challenger's checkpoint, expected about 17:30Z): does the screen stay after the registered matches, or does it run in this gap?

**Run the gradient screen now on dove02 with five workers.** Amend the registration before the first battle.

- Hard stop at 17:20Z, or immediately when the qualifying checkpoint appears, whichever comes first. Keep the cooldown exclusive.
- Preserve completed pairs. Resume unfinished pairs after the registered matches if necessary.
- Score once, after all 64 pairs. Keep every scientific rule unchanged.
- The timing experiment, if earned, retains its original place in the queue.

The estimated 20–35 minutes fits comfortably inside the 70-minute gap. We could have an important research decision today instead of waiting several days.

I verified that completed pairs are saved atomically and skipped on restart. The remaining risk is an early checkpoint, so the automatic stop must be in place before starting.

### What was done (Claude)

- Registration amended, committed (0c24b689) and copied to the cluster at 16:12Z; the first battle started at 16:12:59Z. The time "16:15Z" written in PREREG.md is a slip of mine; the file is part of the registered program and stays as it is.
- The guard was tested first: with the challenger's state or the end of the time everything is gone within seconds, the workers' own process groups too.

## The first number (2026-12-30 16:26Z, scored once)

**R = 1.640 [1.582, 1.701]: go on, measure the time.** 64 pairs of blocks, 131,072 decisions, 38.0% selected; 0 branches failed; 7,877 of 7,877 repeated turns the same as in the battle; both estimators the same on average (p = 0.454). All 64 pairs were played on dove02 between 16:12:59Z and 16:26:46Z; the guard was not needed.

What it means for the second number (arithmetic, not a measurement of C):

- E = R / C at least 1.5 needs C of at most 1.093 (1.134 at the upper end of R).
- An update on a T4 (the rehearsal of MAIN7085's cooldown, dove01, 8 workers): 41,570 decisions in 102 s, 67 s of them collecting, 35 s learning. C = 1.093 leaves 9.5 s for the branches. On the main line's A30: 21.8 s, 11.0 s of them collecting; it leaves 2.0 s.
- 38% of 40,960 decisions are about 15,600 branches an update, each up to two simulated turns and three evaluations (two choices, one value). Ordinary games need about 0.67 turns and 1.33 evaluations for each learner's decision (half of the battles teach both sides), so the branches need about 1.14 times the turns and 0.86 times the evaluations of the ordinary games once more. At the same price for each: C about 1.56 to 1.75 on a T4 and 1.43 to 1.58 on the A30, E about 0.94 to 1.05 and 1.04 to 1.15.

Looked at afterwards, without a rule, from the sketches of the same gradients: the squared length of the mean gradient is 0.0033 +- 0.0007 (ordinary) and 0.0031 +- 0.0005 (paired), a block's noise 0.351 and 0.212. The noise equals the signal at about 110,000 decisions [77,000, 192,000] for the ordinary estimator and 70,000 [53,000, 105,000] for the paired one; an update has 40,960. In the usual quadratic picture, progress for each decision goes with 1 / (1 + that number / batch): 1.36 times as much at our batch, 1.64 only for much smaller batches.
