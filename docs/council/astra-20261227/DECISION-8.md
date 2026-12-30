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

## Fourth answer (16:34:14Z), word for word

Asked with the facts of the section above: does the timing program stay, or not, and what is the next step toward the goal?

#### Decision — finish the timing test, change the research direction

**Yes, honour the registration.** Build the timing experiment now and run it after the registered matches.

I expect it to fail. But the distinction between an estimated cost and a measured cost matters here.

| Quantity | Result |
|---|---:|
| Gradient noise removed | 39.0% [M, derived] |
| Maximum affordable training overhead | 9.3% [D] |
| Expected T4 overhead | 56–75% [E] |
| Expected improvement per T4-hour | 0.94–1.05× [E] |
| Required improvement | 1.50× |

The eight ABBA groups should take approximately **1.2–1.3 T4-hours** [E], before warm-up. Preserve the six-hour total budget and the original decision rule.

Use a genuine batched implementation alongside the ordinary training path. Charge every additional operation. No subsequent optimization campaign if it fails.

The quadratic calculation in point 5 strengthens my pessimism, but it is an approximation for an optimizer that actually performs multiple minibatch updates and three PPO epochs.

#### The more important finding

**We have demonstrated that a substantial fraction of our learning noise is removable.**

The expensive part is discovering it through simulation on every training update.

My next question is whether we can teach a small network to identify that noise from information already available during ordinary training.

I investigated this just now using the completed December ledger, independently of today's gradient measurement.

For each position, I estimated how much one-turn squared gradient could theoretically be removed by a perfect predictor with different information.

| Information available to the predictor | Estimated removable share |
|---|---:|
| True position, ordinary prediction | 29.9% |
| True position and opposing choice | 35.3% |
| True position, gradient-weighted prediction | 52.1% |
| True position and opposing choice, gradient-weighted | **58.5% [42.0%, 73.1%]** |

These are new exploratory measurements from 1,265 positions, with 4,000 bootstrap samples grouped by battle. I used independent sampled actions to estimate the squared conditional expectation, avoiding the optimistic bias from squaring a noisy sample mean.

This is a theoretical opportunity at the logits for one turn. An actual learned predictor could recover considerably less.

#### Next experiment — predict the noise without playing another turn

During training, both players choose their actions simultaneously. We know which action the opponent submitted before either action resolves.

Imagine the opponent chooses a devastating attack. Some of the subsequent deterioration in our position was predictable from that opposing choice, regardless of which move we sampled.

We can subtract that predictable component from the advantage assigned to our move.

Crucially, we can train the predictor to remove noise where it has the greatest effect on the policy gradient.

##### Exact design

For an ordinary training decision with advantage A, sampled action a and policy π, define

`w = 1 − 2π(a) + Σ πᵢ²`

This is the squared length of the log-policy gradient at the logits.

Train a separate small predictor B by minimizing

`w × (A − B)²`

Then use `(A − B) × ∇log π(a)` for the policy gradient.

The predictor receives detached representations of both players' positions before the turn, their existing value estimates, our action probabilities and the opponent's submitted action. It must never receive our sampled action, realized damage, move order or subsequent information.

Its prediction is frozen before evaluating the gradients. The actor never receives privileged information. The ordinary value targets remain unchanged.

The expected unclipped policy gradient is preserved because the baseline is independent of our sampled action conditional on the available information.

**This differs materially from K4**, which replaced the critic inside the advantage calculation and trained it on terminal outcomes (`scripts/netv2_k4/K4-STAGE0-PREREG.md:37–58`). Here the existing critic and advantage calculation stay intact.

##### First test

- Same frozen SIGHT network and opponent mixture as PAIRGRAD.
- 524,288 fresh decisions to fit the predictor.
- Two hidden layers of width 128, GELU, three epochs, AdamW at 0.001.
- Evaluate on 128 fresh, battle-disjoint blocks of 1,024 decisions using the existing PAIRGRAD gradient measurement.
- Apply the correction at simultaneous decisions against network opponents. All other rows remain ordinary and count toward the result.
- No simulator branches.
- Advance to timing only with R ≥ 1.5 and a positive improvement at the 95% lower bound. Require the same E ≥ 1.5 per GPU-hour afterward.

**Budget three dedicated T4-hours initially** [E], after the registered queue and PAIRGRAD timing. Prepare it now. Keep NOAUX and the main training unchanged.

If this fails, close this family of variance-reduction experiments for now. We should then concentrate on whichever of SIZE, MOVES and the searched challengers demonstrates the greatest actual opportunity.

My confidence in the learned predictor is modest. The important difference is that success could improve every subsequent training run without paying for another battle simulation at every selected move.

I checked the completed archives locally. I have not measured the predictor's attainable accuracy, execution cost or effect on playing strength.

### What was checked (2026-12-30, Claude)

- The table of what a perfect predictor could remove is right: 29.9, 35.3, 52.1 and 58.5% [42.0, 73.1], recomputed with a program of my own from the same records (`scripts/netv2_foresee/ledger_check.py`).
- These are shares of one turn's noise. If only this turn's noise shrinks and every turn carries the same noise, this turn holds 1 - (gamma lambda)^2 = 43% of the whole, and a perfect predictor with the best information gives R = 1 / (1 - 0.43 x 0.585) = 1.34 [1.22, 1.46 from the interval]; the bar is 1.5. What a predictor could take from later turns (the critic's lasting error about the hidden part of the position) is not in the records.
- The assumption of equal noise holds in today's games as far as they show it: the first two decisions carry 69.9% of the squared advantage (68.2% weighted with 1 - sum pi^2) [M]; equal noise says 67.7%.
- K4 is as described: critics with and without the opponent's sets, fitted to the end of the battle.

## Fifth answer (16:38:39Z), word for word

Asked with the check above (a perfect predictor of this turn's noise alone gives R = 1.34): does the predictor test stay as designed, change, or is it dropped?

**Keep the predictor test as designed, including R ≥ 1.5.**

I found a way to measure the missing quantity in point 4.

The December luck experiment contains 156 starting positions with eight independent continuations each. We can estimate how much of the advantage is predictable from the starting position by multiplying advantages from different continuations of the same position. That avoids mistaking sampling noise for predictability.

I just performed that analysis on all 1,248 completed continuations, pooling both seats and bootstrapping by starting position.

| Predictable component | Share of squared advantage [M, exploratory] |
|---|---:|
| First-turn contribution to removable noise | 23.9% [15.8%, 31.7%] |
| Additional contribution from predicting later turns | **18.9% [14.1%, 24.1%]** |
| Whole advantage | **42.9% [33.1%, 52.3%]** |

Source data and generation method: `scripts/netv2_ledger/luck.py:102–151`, `evidence/luck/s*.jsonl.gz`.

That corresponds to a perfect position-dependent predictor removing enough noise for **R ≈ 1.75** [D] on this measure, even without observing the opponent's submitted move.

The later component is substantial. The assumption that only the current turn's noise can shrink is too pessimistic.

There is an important counterweight. A predictor using only the disagreement between the two players' value estimates removed just **3.3%** [M] in a leave-one-position-out calculation. The learned predictor will need to understand considerably more than that disagreement.

##### Decision

- Keep the original design, three T4-hour budget and advancement thresholds.
- Train against the **whole advantage**, as specified.
- Preserve the existing queue and PAIRGRAD timing.
- If the predictor fails, close this research direction without another variation.

My expectation remains that failure is more likely than success. But the evidence now justifies the experiment.

The archive uses an older network, joint-turn intervals and unweighted advantages. I have not established the corresponding full-network gradient reduction on SIGHT. That is precisely what the fresh experiment must measure.

### What was checked (2026-12-30, Claude)

- The whole share is right: 42.9% [33.1%, 52.4%], recomputed with a program of my own (`scripts/netv2_foresee/luck_check.py`: 156 positions, 1,248 continuations, products of different continuations only); a perfect predictor gives R = 1.75 on this measure. My split of it differs with the definition: the first turn alone 20.8%, what the later turns add 22.0%.
- So my ceiling of 1.34 was too low: the records do hold the later turns' part, and I had said that they did not.
- For R = 1.5 the learned predictor must find 78% of what a perfect one finds (33.3 of 42.9 points), without the opponent's choice, which adds something.

### What was done (Claude, 2026-12-30 16:35Z to 16:54Z)

- **The cost of the pairs**: `scripts/netv2_pairgrad/time.sh` and `timing/`, registered as the section "The second number, as the program does it" of its PREREG.md. Branches run inside the training's own simulator processes and share the networks' passes with the ordinary games. A trial of four small updates on dove02 ran through (4,652 branches in one update of 9,644 decisions, none lost); its times are not used.
- **The predictor**: `scripts/netv2_foresee` (PREREG.md, foresee.py, score.py, run.sh), with tests.
- Both wait in job 1606162 (it replaces 1606117) behind all registered matches, the cost first.

## Both results (2026-12-30 17:48Z, each scored once)

The person asked at 16:56Z to run both at once; they ran from 17:00:46Z to 17:42Z (dove02) and 17:44Z (dove01). Registrations amended before the start (f1703a0f), programs unchanged.

**The cost of the pairs: CLOSED. E = R / C = 1.417 [1.288, 1.540]; R = 1.640, C = 1.158 [1.075, 1.265].** 36 updates of the real trainer on a T4 with 22 simulator processes, no branch lost, no process restarted.

| mean of 16 updates | without | with pairs |
|---|---:|---:|
| decisions | 42,776 | 42,761 |
| branches | 0 | 15,796 |
| seconds | 61.5 | 71.2 |
| of them the opponents' networks | 17.9 | 20.5 |
| the learner's passes while playing | 3.5 | 7.0 |
| waiting for the simulators | 1.6 | 2.9 |
| the branches' own bookkeeping | - | 1.0 |

- Afterwards, without a rule: the four slowest updates of each kind took 23 to 25 s longer than the other twelve, all of it in the opponents' networks (loading them), the rest was the same (43.5 and 43.9 s without, 50.8 and 50.7 s with pairs). With medians C = 1.17 and E = 1.40: the same result.
- My estimate (C 1.56 to 1.75) was wrong: it took the price of a turn as the same everywhere, and the simulators had time to spare while the networks worked.
- Not measured: the main training's machine (A30, 28 simulator processes, learning twice as fast), where the part of the branches may be larger.

**FORESEE: CLOSED. R = 1.021 [0.994, 1.049]**, same mean p = 0.222. B was used at 84.9% of 131,072 decisions and foresaw 3.4% of the weighted square of the advantage there. In the last of its three passes over the games it learned from it was at 16%: it learned those games more than anything general.

## Sixth answer (17:51:59Z), word for word

#### Decision — PAIRS closes, but the finding matters

**Keep the registered verdict. Do not run Stage 2, lower the threshold, or optimize the implementation further.** Preserve the code and results.

I was substantially wrong about the simulation cost. The trainer absorbed much more of the additional work than I expected.

| Measurement | Result |
|---|---:|
| Gradient noise removed | 39.0% [D] |
| Additional training time | 15.8% [M] |
| Gradient efficiency per hour | **1.417× [1.288, 1.540] [M]** |
| Estimated learning progress per hour at our batch size | 1.17× [E] |
| Actual improvement in playing strength | Unknown |

This is a genuinely positive research finding. The confidence interval supports improved gradient efficiency. It misses the threshold we set for investing another 31 A40-hours in determining whether that translates into stronger play.

Even if the estimated 17% improvement transferred perfectly to our historical training curve, it would buy approximately **0.5–1.2 additional raw Elo per week** [E]. Our deficit is around 105.

I would reconsider PAIRS if independent evidence emerges that credit assignment is limiting our eventual playing strength, rather than merely the speed of learning.

**FORESEE closes completely.** Its held-out result is sufficiently clear.

#### What happens next

I want the next decisions to be about winning battles.

##### 1. Prepare the next arena trial immediately

Finish MAIN7085 and SIXTURNS under their existing rules. Give qualifying challengers priority for the Foul Play check, followed by a 3,000-battle randomized arena trial.

At the measured 152 battles/hour, that is approximately **20 hours per trial** [D].

If both qualify, MAIN7085 goes first. Do not combine the changes without testing the combination.

**There is a concrete problem to fix now.** `scripts/netv2_harm/run.sh:26–30` hardcodes eight turns and 64 worlds for both arms. `score.py:39–44` checks for those same settings.

If SIXTURNS qualifies, the current machinery would test SIGHT against itself and accept the run.

Make the search configuration specific to each arm, pin both configurations in the registration and verify each manifest independently. Include a regression test that rejects two identical search configurations in the SIXTURNS comparison.

##### 2. Let MOVES determine our next research investment

This is now the most important diagnostic in the queue.

If knowing hidden moves clears its registered threshold, invest in inferring them from battle history, including observed damage, move order and the opposing player's choices. Measure how much of the demonstrated advantage honest inference recovers.

If it fails, close that direction. We have already spent considerable effort improving beliefs without establishing sufficient practical benefit.

##### 3. Finish SIZE and NOAUX unchanged

- **SIZE BIGGER:** run the registered independent repeat.
- **SIZE STAY or OPEN:** remain at 5.8M for now.
- **NOAUX:** retain its A40 allocation. Its matched control already exists, making it relatively inexpensive.

Keep accelerated sighted main training uninterrupted.

##### 4. No additional learning experiment tonight

We have several imminent results that could change which problem deserves our next substantial investment. I would use the intervening engineering time to make promotion immediate and reliable.

I do not want us to mistake an interesting improvement in a mathematical proxy for progress towards first place. The next milestone is a challenger that demonstrably wins more games with search and survives comparison on the public arena.

I reviewed the registered programs and completed results. I have not independently recomputed the cluster measurements or opened any unfinished scores.

### What was checked and done (Claude, 2026-12-30 17:52Z to 18:10Z)

- **The gap in the promotion check is real.** `run.sh` had one `--deep` setting for both players and `score.py` asked for that same setting twice; there was no test. For a new network that was right (SIGHT, 12-25). SIXTURNS would have been SIGHT against itself, near 0, and "on to the arena trial". No such run was ever made.
- **Repaired** (commit 5381fbc0): `scripts/netv2_harm/arms.py` is one table of the two players for the runner, the scorer, the arena trial and the tests. Both searches are files that belong to the registration; the scorer reads from the record of each run what was played and compares each arm with its own line. `tests/test_harm.py` rejects two identical searches in SIXTURNS, one wrong arm in one part, the wrong network, a changed file and a wrong order.
- **Registered before any score of either match:** the checks (`scripts/netv2_harm/PREREG.md`, seeds 8303000 and 8304000) and TRIAL 4 (`scripts/pkmnbot/TRIAL4-PREREG.md`, 3,000 battles, the rule of TRIAL 3).
- **Promotion no longer waits for a person.** `promote.sh` runs on the 24-core machine as soon as a match is whole, before anything that follows it: the match's one score, after ADVANCE the check against Foul Play (about 6 hours), after a pass the test of the trial's program. `pkmnbot/live/trial.sh` on the login node then puts the trial online in the bot's own job, never beside the old bot, and takes it back if no battle is played.
