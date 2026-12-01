### critique of A1: Coherence-matched PPO batches that also relax pathological clipping
- verdict: PROMISING-IF-FIXED
- fatal flaws: Stage 1 kills only when the upper CI is below 50%, so a null result passes. Changing rollout and batch together confounds gradient averaging with eightfold fewer optimizer updates. Even 32,768 remains 6–21× below `dg-06`’s estimated critical batch. The matched 200M experiment costs at least 400M/5.6M ≈ 71.4 A40-hours before cooldowns, not 45–65.
- fixable flaws and the fix: First test `batch=8192` with the 40,960 rollout unchanged: four 2,048 microbatches, exactly five batches per epoch. Increase rollout length only after batch averaging independently wins.
- evidence check: `dg-06`, `g9q-29/31`, and `g9q-34` are cited correctly, but none establishes that clipping causes a random walk; clipping can coexist with useful expected descent.
- better kill test: Measure gradient MSE against independent full-rollout reference gradients, then run a 60–100M batch-only fork and cooled control. Require mean ≥52% and lower paired 95% CI >50% over 4,000 pairs.
- my estimate of the effect: 0 to +1.25 points raw vs Foul Play @200k.
- rank among critiqued proposals: 4

### critique of A2: Replace uniform critic pooling with visibility-aware attention pooling
- verdict: DUPLICATE
- fatal flaws: The core mechanism duplicates B2, while B2’s frozen-policy leaf-first experiment isolates the claimed search benefit much better. A2’s 200M RL fork mixes value representation, advantage estimation, policy drift, and search effects. Outcome Brier improvement does not establish better candidate-leaf ordering.
- fixable flaws and the fix: Consolidate under B2. Only after a frozen-trunk critic improves actual lookahead2 play should a separate PPO fork test raw-policy benefits.
- evidence check: `model.py:437-440`, `dg-08`, `la2-len1`, and `ns-25` are represented correctly. `dg-06`’s 3–4% value/policy gradient ratio is not evidence that pooling is defective. `ns-25` used `cd@805`, so it does not prove leaf evaluation limits `cd@2030`.
- better kill test: Battle-bootstrap confidence intervals over independent games, add held-out pairwise leaf-ranking accuracy, then compare old/new leaves at equal leaves and equal wall time using the same `cd@2030` policy.
- my estimate of the effect: raw 0 to +0.75; lookahead2 0 to +1.0 point.
- rank among critiqued proposals: 7

### critique of A3: Privileged-team critic as an unbiased policy-gradient control variate
- verdict: PROMISING-IF-FIXED
- fatal flaws: None mathematically, provided the baseline is strictly pre-action and every privileged-to-actor gradient path is blocked. However, RMS matching only controls average magnitude; it does not prevent changed gradient tails, clipping, or PPO ratio dynamics. Better privileged value accuracy can still increase score-weighted gradient variance.
- fixable flaws and the fix: Replace the arbitrary cosine-improvement threshold with gradient MSE against independent large-batch reference gradients. Unit-test hidden-team, opponent-action, bootstrap-state, and trunk leakage. Use a 60–100M fork before contemplating 200M.
- evidence check: Correctly distinguished from GAE (`g9q-09/10`), public pooling, and `ns-30`; P4 remains untested rather than refuted. `dg-06` motivates variance reduction but supplies no evidence that hidden-team uncertainty is the reducible component.
- better kill test: Fit public and private heads on identical battle-disjoint data, then compare paired score-weighted gradient MSE and independent-half cosine on fresh rollouts. Any RL GO requires lower 95% CI >50%, not merely absence of harm.
- my estimate of the effect: 0 to +0.75 points raw vs Foul Play @200k.
- rank among critiqued proposals: 3

### critique of A4: Replace the static frozen-opponent subsidy with variance-targeted historical PFSP
- verdict: WEAK
- fatal flaws: The curriculum diagnosis is speculative: `g9q-34` shows plateaued improvement, not wasted opponent mass. Targeting p=0.45 can discard easy opponents that stabilize generalization while overtraining narrow snapshot matchups. Sixty-four candidate estimates from 128 pairs each are noisy and multiplicity-prone.
- fixable flaws and the fix: Initialize posteriors from existing collector logs instead of purchasing 16,000 new games. Report posterior effective sample size and reallocated-mass uncertainty. Preserve a fixed historical evaluation suite, but require an actual training gain rather than another no-harm gate.
- evidence check: The 49/36/10/5 mixture and `ns-30` distinction are correct. `ns-30` rules out one easy exploit against `cd@1350`; it says nothing about PFSP efficacy. The Stage 1 matched 200M cost is again understated.
- better kill test: After a log-only reallocation audit, run one 60M PFSP fork against an unchanged same-checkpoint control. Require lower h2h CI >50% over 4,000 pairs and no degradation across opponent-diverse suites; otherwise stop.
- my estimate of the effect: −0.5 to +0.5 points vs Foul Play @200k.
- rank among critiqued proposals: 8

### critique of B1: Make the simulated opponent act on public information, not our private team
- verdict: STRONG
- fatal flaws: None in the information-set principle. The serious risk is implementation correctness: after a candidate move, switch, or Tera, the opponent’s information set must include that public reveal. A single static `Iₒ` per root would retain another information error. A poorly calibrated reverse posterior can also be worse than clairvoyance.
- fixable flaws and the fix: Add explicit calibration tests for q(z|`Iₒ`) against held-out hidden attributes, including post-action reveals. Report equal-leaf and equal-wall-clock comparisons; information-set sharing must not win merely by changing compute.
- evidence check: `ns-32` versus `g9q-32` gives only an unpaired ≈0.8-point difference; `ns-20` is 1.3 [−2.71, 5.31]. `ns-25` used `cd@805`, so flat deepening is suggestive, not proof of this diagnosis.
- better kill test: Keep the counterfactual TV/action-flip gate, add posterior log-loss/calibration and action-dependent reveal cases, then run 4,000 pairs using current `cd@2030`, diverse frozen opponents, and both compute matchings before the FP benchmark.
- my estimate of the effect: +0.25 to +1.5 points for repaired lookahead2; deeper-search upside remains unpriced.
- rank among critiqued proposals: 1

### critique of B2: Replace the diluted 12-mon mean with a dedicated critic readout
- verdict: PROMISING-IF-FIXED
- fatal flaws: No fatal design error, and the frozen-policy leaf comparison is the right isolation. But 80,000 held-out transitions are not 80,000 independent observations; battle clustering may leave the 2%/4% Brier gates badly underpowered. Better outcome calibration can coexist with worse tactical leaf rankings.
- fixable flaws and the fix: Power the gate by number of independent games, add pairwise ranking on states whose candidate leaves have different realized returns, and use current `cd@2030` rather than only older internal opponents.
- evidence check: This is materially the same architecture as A2, contrary to any implication that these are independent bets. `ns-16/17` and P4 are correctly distinguished. `dg-06` does not independently implicate the readout.
- better kill test: Require calibrated Brier and leaf-ranking gains with game-bootstrapped CIs, then old/new lookahead2 leaves at identical policy, leaves, and wall time. Do not launch PPO unless this direct deployment test wins.
- my estimate of the effect: lookahead2 0 to +0.75; subsequent raw-net gain 0 to +0.5 points.
- rank among critiqued proposals: 6

### critique of B3: Inject explicit mid-network matchup tokens for tactical calculation
- verdict: WEAK
- fatal flaws: Stage 0 trains auxiliary readouts, not the proposed mid-network cross-attention pathway; it can pass while the actual intervention fails. Next-exchange HP/faint prediction rewards local damage fitting, not winning decisions. Posterior averaging over four moves can erase decisive low-probability coverage—the exact tactical cases invoked as motivation.
- fixable flaws and the fix: Probe the actual zero-initialized inserted block, include species-held-out and rare-coverage tactical states, and measure final-return/leaf-ranking improvements. Treat short-game effects as secondary until a game-level power analysis supports them.
- evidence check: `dg-08`, `v2g4-16`, and `la2-len1` do not localize errors to missing matchup tokens. Jaxcalibur’s architecture is an existence proof, not transfer evidence. Matched 150M treatment/control training costs ≈53.6 A40-hours before its throughput penalty, not 28.
- better kill test: Test the real adapter offline, then require an overall 60–100M fork win with lower CI >50%; do not demand an underpowered +4 short-game subgroup effect at 30M.
- my estimate of the effect: −0.25 to +0.75 points overall; no credible +2–6 short-game promise.
- rank among critiqued proposals: 9

### critique of B4: Add public-history tokens before attempting recurrent belief read-back
- verdict: PROMISING-IF-FIXED
- fatal flaws: “Eight tokens” is underspecified: eight events, turns, or reveals encode very different games. Next-action prediction can improve by memorizing self-play habits while harming general strength. Randomly initialized history inputs can also disrupt a warm-started plateaued policy before learning begins.
- fixable flaws and the fix: Specify an exact public-event grammar and window, zero-initialize new input/output pathways, and hold out entire opponents, teams, and species—not merely battles. Keep per-side routing and test routed frozen opponents explicitly.
- evidence check: `dg-09` and `g9q-33` are correctly distinguished. `dg-08` and `v2g4-16` provide no direct evidence that missing temporal evidence causes the gap. The matched 150M cost also omits the control arm.
- better kill test: Evaluate next-action and return probes on cross-checkpoint, opponent-held-out logs; require calibration and return gains, not just CE. Then run a 60–100M routed fork with 4,000 pairs and an opponent-diverse suite.
- my estimate of the effect: 0 to +1.25 points raw vs Foul Play @200k.
- rank among critiqued proposals: 5

### critique of B5: Move PPO toward its measured gradient-noise scale
- verdict: PROMISING-IF-FIXED
- fatal flaws: As written, the implementation arithmetic is wrong: four 2,048-microbatch gradients give 8,192 samples, not 16,384. Moreover, 40,960/16,384=2.5, so the stated rollout, batch size, and three complete epochs cannot all remain unchanged without partial, dropped, padded, or cross-rollout batches.
- fixable flaws and the fix: Use `batch=8192` with four microbatches—exactly five optimizer batches per epoch—and adjust the Stage 0 noise-reduction threshold accordingly. Alternatively, 16,384 needs eight microbatches and an explicitly justified partial-batch scheme.
- evidence check: `dg-06`, `g9q-29/31`, and `g9q-34` are cited correctly. Same-checkpoint virtual aggregation cannot establish that larger batches improve nonstationary PPO training.
- better kill test: After the arithmetic correction, run one unchanged-lr batch-only arm and same-checkpoint control for 60–100M. Pre-register one decision evaluation; any subsequent lr arm requires a fresh confirmation to avoid winner’s curse.
- my estimate of the effect: 0 to +1.0 point raw vs Foul Play @200k.
- rank among critiqued proposals: 2

## synthesis from Member C
- best roadmap (any member, including your own R1): **1)** Keep A30/G9q untouched and run only cheap gates in parallel: VM/CPUs execute B1/C3’s action-aware counterfactual and posterior-calibration diagnostics; A40 performs the corrected B5/C1 virtual-batch gradient study; the data host prepares battle-clustered value/history probes and mines existing opponent logs. Retain, but do not consume, the benchmark slot. **2)** If its gate passes, implement B1 and test equal-leaf plus equal-wall lookahead2 over 4,000 pairs on the data host. Simultaneously, A40 runs exactly one corrected batch-only 60–100M fork against a same-checkpoint cooled control—no lr, privileged critic, history, or pooling stacked in. **3)** Queue A3/C2 only if its independent-reference gradient-MSE gate passes; otherwise use A40 for B4 history or B2’s leaf-first route, never both in one fork. Extend only decisive winners to 200–300M. **4)** Send h2h winners to the benchmark slot for 1,000 fixed-200k FP games, then replicate separately on gen4/T4. Do not fund another 670M or 2.7B comparison before these gates.
- what everyone missed: The central “short-game deficit” is a **post-outcome stratification**: final game length is affected by the policy and result, so it is not a clean tactical subpopulation. All three members nevertheless use it to justify value pooling, matchup tokens, history, and information-set repair. Before expensive forks, build a fixed-turn, team-matched, decision-level error benchmark that identifies which observable actions actually lose equity. A second systemic blind spot is reliance on selected internal h2h wins plus an assumed 0.5× FP transfer; sequential multi-arm selection and non-transitive opponent gains can manufacture apparent progress without general-strength improvement.
