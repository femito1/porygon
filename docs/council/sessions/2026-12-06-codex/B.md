# Codex council B — tactical strength, information constraints, and honest gates

2026-12-06. Independent R1, adversarial exchange with A, and revised recommendations.
Measured claims below cite repository row IDs or executed local checks. Costs and gains are estimates unless explicitly stated otherwise. No strength gain has been demonstrated by this session.

## Main findings

1. **The proposed K1 information-set repair is still given unrevealed species.** `scripts/netv2_k1/k1_public.py:131–154` constructs every own-team slot from the private request when random-battle logs lack `|poke|`. The other player does not know unseen bench species, their levels, or their team order. Its `seen=False` flag does not remove these inputs: `draw_one_team:181–197` samples a species-conditioned set for every slot. Existing invariance tests change sets while preserving species, so they cannot detect this problem. This concerns a killed research repair; production already uses a different information approximation.
2. **The repair averages separately solved games.** `scripts/netv2_k1/k1_repair.py:408–415` solves each hypothesized own team separately, then averages its opponent strategies. Generally, an expectation of clairvoyant best responses is not a best response under uncertainty. A legal shared opponent strategy must be optimized jointly over all indistinguishable own types. Invariance alone cannot establish that correctness.
3. **K0 is not an independent decomposition of true strategic errors.** `scripts/netv2_k0/k0_run.py:49–65` calls the production leaf critic in a true world, then averages uniformly over the opponent's legal actions. The same critic helps choose and judge probes. Its 17 policy / 14 leaf / 11 opponent winners among 200 states (`k0-s0`) are hypotheses under that proxy, not causal error-source counts or independent lost win probabilities. One probe wins by construction; an inaccurate critic or unrealistic uniform opponent can determine the label.
4. **K6 tested a restricted input model.** `scripts/netv2_k6/k6_public.py:7–38` supplies only 15 numbers per slot: flags, HP fraction, and raw IDs of already revealed item/ability/moves. It omits species, level, base-network context, and damage/speed events. `k6_belief.py:23–40` is a shallow tanh update; history windows were disabled following K5's kill. Its negative result (`k6-s0`) applies to this species-blind detached probe, not to all useful recurrent belief systems. This does not justify repeating it unchanged.

## R1 proposals, revised after challenge

### B1 — repair information constraints before spending on more search

Claim: a correctly formed two-sided Bayesian game can avoid clairvoyant replies that suppress tactical surprises. Whether this improves battle strength remains unknown.

Let z be our private type and k the opponent's private type. Solve `max_{x_z} min_{y_k} Σ_zk p(z,k) x_zᵀ M_zk y_k`; x may depend on z, y on k, and neither on the other player's hidden type. Correlated weights matter when conditioning on generator constraints or observed play. Action identities must agree across the unobserved other-type axis, including switches and Tera actions.

Concrete counterexample: one row per own type, equally likely, matrices `[0,1]` and `[0.8,0.6]`. Separately solving then averaging gives opponent mixture `[0.5,0.5]` and payoff 0.6. A shared opponent instead chooses column 0, giving 0.4. The complete-information expected minimum is 0.3; all three quantities differ.

Delivered research-only `src/porygon/bayesgame.py`, with arbitrary joint priors, heterogeneous type action sets, legal masks, alternating regret matching+, and exact best-response saddle gaps. Tests cover the counterexample, correlation, matching pennies, private-type conditioning, masks, zero-probability types, invalid inputs, relabeling, and weight scaling. Production is untouched. A independently reviewed the formulation.

Mandatory remaining gates: protocol-only observer reconstruction; same-public-log permutations of hidden species, sets, Tera, and private order; generator-consistent unknown-team prior; semantic action alignment; parity and outcome tests. Do not fake unknown species or treat type relabeling as hidden-species invariance. A first-person opponent network prior is a cheaper alternative play arm; the solver need not be the first production experiment.

Cost: local algebra/tests below 1 CPU-minute; full public-view adapter engineering unestimated. A 400-position comparison could cost roughly 1–6 GPU-h depending on hypothesis count and caching, followed by the ordinary fixed-n games. No full search implementation is authorized by this result.

Strongest objection from A: search currently adds little, and the base net is likely more important. Accepted. This is a correctness prerequisite and an inexpensive reusable artifact, not a claim that search is our main bottleneck.

### B2 — replace final-length narratives with fixed-turn outcome interventions

Claim: a fixed-turn, independently scored tactical diagnostic can identify trainable early errors without confusing fast losses, fast wins, and difficult teams.

Select one decision per battle closest to a fixed early turn before inspecting winner or final duration, stratifying only on pre-action public attributes. Include all eligible battles, retaining terminal/short-before-turn counts as explicit missingness. For candidate actions, replay identical public prefixes and use independent seeded continuation outcomes against several frozen opponents. Compare paired outcomes at the battle level, with uncertainty; add an oracle hidden-world variant only as a privileged-information diagnostic (finite candidate-limited rollouts do not furnish a rigorous upper bound). Do not deploy an oracle policy.

Start with 100–200 states, 2–4 actions, and 16–32 continuations per action. This means about 3,200–25,600 continuation games, not that many independent starting states. Common random numbers may reduce variance but do not guarantee comparable trajectories after actions diverge. Reserve held-out battles for any resulting policy or curriculum. A state-clone/replay continuation harness is required and has not been implemented here.

Decision: report only confidently separated action pairs, the coverage of those pairs, and disagreement with the frozen critic; never force every state into an error class. A follow-on tactical reset curriculum uses public-information policies, corrected terminal rewards, a continuing mix of normal starts, and normal full-game confirmation. No short-game-length reward or final-length conditioning.

Estimated pilot cost: 2–8 GPU-h plus harness development, highly uncertain; measured throughput of complete ordinary games is not automatically continuation throughput. A 100M paired curriculum fork would then cost approximately 35–40 GPU-h including cooldowns near 1,600 decisions/s, conditional on a justified pilot.

Strongest objection: noisy rollout policies do not establish optimal actions, and resetting can distort occupancy. Accepted; this estimates conditional policy improvement, not minimax regret, and general-strength games remain decisive. K0's existing proxy is insufficient to choose the curriculum.

### B3 — target tactical feature errors by their actual decision impact

Documented open fidelity issues remain in `fastenv/js/encoder_v2.js:34–40`: removed items encoded unknown, weather age reset, and missing pre-Tera auxiliary supervision. Own pre-Tera visibility was PARK at 30M (`g9q-33`), not established useless. `src/porygon/v2/damage.py:68–87` explicitly treats hidden stats as posterior means and approximates KO probability with expected multipliers, ignores correlated sets and several mechanics.

Test one issue at a time against simulator outcomes on legal, public-information fixtures, measuring KO/order disagreement and changes near action boundaries. Uncertainty matters: `P(damage ≥ HP)` is generally not the threshold applied to expected damage. Prefer exact correlated-set mixture features for the active tactical matchup before adding many transformer tokens or repairing every rare mechanic. Require meaningful frequency in a preregistered fresh battle sample; a rare synthetic discrepancy alone is not a strength case.

Estimated offline cost: 0.5–3 GPU-h for auditing/scoring, CPU simulator work separately. If abundant, one routed feature arm versus matched control for 100M plus cooldown is approximately 35–40 GPU-h near 1,600 decisions/s. Retain per-side legacy encoder routing. Holdout games must establish a gain before adoption.

Strongest objection: known fidelity bugs are not necessarily limiting and can change familiar input semantics. Accepted. Prior P1 is inconclusive, and damage mismatch frequency must be established before a long fork. Do not bundle a dozen fixes and call the result mechanistic evidence.

### B4 — test information sufficiency before another memory architecture

K5 and K6 do not warrant another blind history/recurrent fork. First compare existing species-conditioned static set posterior, current auxiliary heads, and a rich legal public-event representation on *unrevealed* attributes and tactical action rankings. Keep whole-battle/opponent holdouts. A recurrence probe should receive the species and instantaneous state that a real policy knows, plus events carrying information absent from the current observation. Otherwise success/failure may just describe an artificially deprived baseline.

Cheap falsification: if public events give no held-out improvement over a static species posterior or the current encoder under adequate features, park memory. If a gain appears only in revealed attributes, it does not establish hidden-state prediction. Report macro and battle-weighted performance separately; early unrevealed and late revealed states have different difficulty.

Estimated diagnostic cost: 1–4 GPU-h using existing samples if all inputs exist; recollection cost unknown. No RL branch until this distinct sufficiency question passes. This is a new experiment, not a reinterpretation that overturns K5/K6's locked kills.

### B5 — use actual policy progress to audit PPO stagnation

A's outer-rollout proposal is worth testing: 40,960→163,840 samples per policy refresh with inner minibatch 4,096, same optimizer/epochs, and no new algorithm. K2's 32,768 inner-batch gate failed cosine 0.02381 versus 0.025 despite 7.19× MSE reduction and no clipping (`k2-s0`), but K2 never stepped Adam and cannot settle improvement per GPU-hour.

My challenge: larger outer rollouts also allow 120 rather than 30 optimizer steps before refreshing behavior data. This changes within-update staleness and total KL; collecting longer trajectories is not equivalent to more independent environments. The paper motivating A's proposal does not eliminate those issues. Log KL by epoch and policy refresh, action entropy, clipping, frozen-opponent results, total decisions, optimizer steps, and wall/GPU-hours. Record rollout-end bootstrap/drain changes too. A accepts these limitations.

Correction to my initial message: production `train.py:551–555` retains tails of length at least 2, so inner batch 32,768 with rollout 40,960 has **6 optimizer steps across 3 epochs**, not 3. The frozen K2 probe drops its 8,192-row tail and measured only full batches. Its clock and production's differ.

Use an actual-update safety pilot before 50–100M matched forks, holding the chosen config fixed after the pilot. Estimated paired fork cost 19–38 GPU-h including cooldowns near 1,600 decisions/s. Do not choose a winner based only on gradient MSE, clip coefficient, or training loss. A nonresult under a small pilot is inconclusive, not a reason to lower thresholds after seeing data.

## What the prior kills establish

| Result | Supported conclusion | Unsupported broad conclusion |
|---|---|---|
| K1 incumbent PASS | Private-set changes strongly affect current simulated reply (284/400 high TV; 185 root flips) | Every change is harmful in games |
| K1 repair KILL | Locked repair failed ECE 0.03358 > 0.02; NLL actually improved 38.17% | Public-information search cannot work, or posterior NLL worsened |
| K2 KILL | Frozen-gradient configuration missed its prespecified joint thresholds | Larger outer rollout, changed Adam geometry, or lower-variance PPO cannot help |
| K3 KILL | Frozen attention-readout probe slightly worsened held-out Brier versus matched fresh mean | Full end-to-end value representation cannot improve tactical ranking |
| K4 KILL | This privileged baseline worsened residual MSE and coherence | Privileged information has no value in principle |
| K5 KILL | Ordered-history probe failed against both observation and shuffled controls | All event features or recurrent training are useless |
| K6 KILL | Restricted species-blind detached recurrent probe did not beat its controls | A properly featured belief state cannot improve decisions |

Respect every original locked verdict. New mechanisms need new preregistrations and should not become an excuse to repeat failed arms indefinitely.

## The 75% Jaxcalibur estimate

Primary source read this session: https://jaxcalibur.github.io/ — peak Jaxcalibur Elo 2557, Foul Play historical peak about 2341; raw net about 2400 and search adds 100–150 are author estimates. The page supplies no controlled head-to-head rate against our fixed-200k FP build.

Under a single transitive Elo model, `P = 1 / (1 + 10^(-Δ/400))`: Δ216 gives **77.6%**; 75% corresponds to Δ190.8. Thus 75% is a reasonable rough aspiration under that model, but **neither necessary nor sufficient** to beat Jaxcalibur. Peak selection, different dates/metagames, rating pool changes, unknown FP search budgets, nontransitive matchups, and opponent-specific styles break the identification. A 64% rate implies about +100 Elo over that particular FP opponent under the same model, but cannot be directly converted to a Jaxcalibur head-to-head prediction.

Recommendation: keep FP@200k as one fixed yardstick; add raw-net and search opponents, a frozen opponent matrix, unseen seeds, and direct Jaxcalibur evaluation when available. Report budgets and metagame/server versions. Do not train or distill Jaxcalibur games. The user-account challenge remains a separate account-authorized operation under standing rules.

### Fresh external-source correction: MissingNo.Zero, December 1

Fresh `websearch.web_fetch` of https://github.com/nickgreenquist/missingno-zero on 2026-12-06 returns the December 1 README. Its latest self-reported gen9 results are **71.4% ± 3.0 without search and 81.2% ± 2.6 with search**, about 900 battles per column, and peak ladder Elo 2529. The repository's previous 66.7% raw-net comparator and statements that MissingNo.Zero has no gen9 search are stale. The current README says code and weights remain unreleased.

These are external author reports, not our measurements. The README says a fixed FP search budget but gives no exact iteration count, version, paired-seed protocol, or directly matched server/metagame setup. Its plus/minus intervals need not use our duplicate-pair estimator. Consequently, 81.2% does **not** establish an apples-to-apples 20-point advantage over our roughly 61% at FP@200k, and crossing 75% on our harness would not demonstrate that we surpass this agent or Jaxcalibur. Nor does this result prove MissingNo.Zero is stronger than Jaxcalibur. It establishes that Jaxcalibur's status as the strongest comparator should be revisited rather than presumed.

The 9.8-point raw/search difference is descriptive across its two columns, with no stated paired covariance here. It strengthens the case that search can add meaningful strength to a strong policy in some implementation; our own small lookahead gains do not establish a universal ceiling. It does not identify which search mechanism would transfer.

The README also reports post-optimization gen9 random-battle throughput around **340 games/s using a three-times-larger network on one GPU**, versus about 30 in its stated pre-optimization setup (11×), and roughly $0.57 per million games. Hardware, decisions per game, exact timing inclusion, and optimization details are unspecified; its campaign table separately reports around 64 games/s under another setup. These figures support investigating pipeline efficiency, but neither 11× our throughput nor the same dollar cost nor the same trained strength follows. Use decisions/s, games/s, GPU model, CPU count, learner fraction, and held-out strength per GPU-hour on a pinned recipe before making compute claims.

Updated practical bar: our fixed-budget FP benchmark remains a stable internal axis; approaching world-best requires direct or cross-play evidence against both leading closed agents, alongside a frozen opponent matrix and public-ladder evidence under matched rules. Seventy-five percent is a provisional milestone, not a certificate of world-best strength.

## Why short games need a different question

`dg-08` reports 53.4% below 25 final turns versus 64.6% in longer games; `la2-len1` short search gain is -3.0 ± 7.7 points in just 133 pairs. These show a descriptive pattern, not that search cannot help or that game length causes errors. Policy, team imbalance, and outcome all affect final duration; conditioning on duration can create selection bias. Faster wins can even lower the measured short-stratum win rate depending on how games move between strata.

Use fixed early decisions and pre-action threat/uncertainty categories, report overall win rate as primary, and treat final-length tables as descriptive. Useful tactical objectives include better KO-trade evaluation, calibrated surprise handling, and damage/order fidelity. Simply encouraging longer games or oversampling already short lost games is not an adequate solution.

## Reproducible public-species finding

Executed with only `SimpleNamespace` fixtures and the existing K1 helper. Both fixtures use the identical public log `[['', 'switch', 'p1a: Lead', 'Pikachu, L80', '100/100']]`; private team has a Pikachu lead and one hidden species. `public_slots` returned:

```
hidden mewtwo:   [('pikachu', True), ('mewtwo', False)]
hidden magikarp: [('pikachu', True), ('magikarp', False)]
```

The differing unseen species propagate to species-conditioned hypotheses. No hidden-species invariance regression is claimed for the standalone solver, which has no observer reconstruction. This remains a mandatory integration gate.

## R2 challenges and R3 decisions

A challenged B1's opportunity cost, the missing public-team prior, action identity alignment, payoff calibration, and whether first-person policy priors would be cheaper. KEEP the mathematical solver and protocol audit; REVISE the production proposal to require a real adapter and measured outcome benefit first. Explicitly do not equate low solver exploitability with low battle exploitability.

B challenged A's batch interpretation: lower gradient MSE and relaxed clipping do not prove better Adam progress; static gradient averaging naturally reduces variance, and learning clocks differ. A revised toward an outer-rollout hypothesis, actual-update tests, per-epoch KL, independent collection blocks, and equal-compute evaluation. ADOPT B5 only in that revised form.

KEEP B2 as a diagnostic design, not a proven curriculum. KEEP B3/B4 as narrowly scoped alternatives with inexpensive information/frequency checks. WITHHOLD any predicted multi-point gain: the current evidence does not support a credible numerical strength forecast.
