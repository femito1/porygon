### critique of B1: Make the simulated opponent act on public information, not our private team
- verdict: PROMISING-IF-FIXED
- fatal flaws: none. However, activity metrics do not establish that opponent-view simulation is *better*; a noisy reverse posterior can change many actions while degrading search.
- fixable flaws and the fix: Keep one calibrated opponent belief per information set and action history; do not independently resample private attributes at successive replies, which creates an amnesiac, strategically inconsistent opponent. Add posterior calibration and strict invariance tests before playing games.
- evidence check: `ns-32` versus `g9q-32` is unpaired, so “+0.8” is descriptive only. `ns-25` shows extra leaves were flat, not that information structure was responsible. `la2-len1` has only 133 short pairs and −3.0±7.7, far too imprecise to prove search cannot help short games. MissingNo.Zero’s 61.6→67.5 gen4 search gain is correctly cited.
- better kill test: Require exact reply invariance under private-team counterfactuals, improved held-out opponent-view posterior log-loss, then equal-leaf old/new search over 4,000 pairs against `cd@2030` plus mixed frozen opponents.
- my estimate of the effect: +0.2 to +1.2 points vs Foul Play @200k.
- rank among critiqued proposals: 1

### critique of B2: Replace the diluted 12-mon mean with a dedicated critic readout
- verdict: DUPLICATE
- fatal flaws: none mechanistically, but this substantially duplicates A2, including visibility-aware attention pooling and separate raw/search evaluation.
- fixable flaws and the fix: Four hundred eighty thousand correlated states are not 480,000 independent observations; report numbers of battles and short-game battles. A freshly trained mean baseline must receive tuning parity with attention. Most importantly, outcome Brier improvement does not establish better candidate-leaf ordering.
- evidence check: `model.py:437-440` and `dg-06` are represented correctly. `ns-16/17` concerned a different NNUE student, so they do not refute this. `ns-25` and `la2-len1` are merely consistent with leaf error, not evidence for it. Claims about MissingNo.Zero’s value-path repair are not established by the supplied dossier.
- better kill test: Use 2M battle-disjoint transitions and require both calibrated return prediction and improved pairwise ranking of candidate leaves against sampled rollout outcomes. Then compare equal-leaf lookahead2 over 4,000 pairs.
- my estimate of the effect: 0 to +0.8 points vs Foul Play @200k.
- rank among critiqued proposals: 7

### critique of B3: Inject explicit mid-network matchup tokens for tactical calculation
- verdict: WEAK
- fatal flaws: The Stage 0 probe is close to circular: features constructed by `damage.py` are tested on their ability to predict HP loss and faints. Passing would not demonstrate a useful new representation, much less better policy decisions.
- fixable flaws and the fix: The indispensable baseline is simply appending the same damage scalars to existing active/reserve tokens. Continue only if the 24-token architecture beats that cheap baseline. Clarify whether matchup tokens join layers 3–4: expanding 21→45 tokens makes self-attention cost roughly 4.6× in those layers, so the claimed 10–20% slowdown is unsubstantiated.
- evidence check: `dg-08`, `v2g4-16`, and `la2-len1` establish neither a representation bottleneck nor a specific matchup-token remedy. Jaxcalibur’s architecture is correlational evidence. A 30M fork is especially weak after `g9q-33` remained inconclusive at 30M.
- better kill test: Offline comparison against direct damage-feature injection, followed by a ≥100M fork; treat short-game results as secondary because the short stratum is underpowered.
- my estimate of the effect: −0.2 to +0.6 points overall vs Foul Play @200k.
- rank among critiqued proposals: 8

### critique of B4: Add public-history tokens before attempting recurrent belief read-back
- verdict: PROMISING-IF-FIXED
- fatal flaws: none, but “eight public event tokens” is underspecified: event window, turn ordering, side encoding, and multiple events within one turn materially determine whether this is useful history or an ambiguous bag.
- fixable flaws and the fix: Specify the last eight chronologically ordered public events with absolute/relative turn and side features. Add a shuffled-history control and evaluate probes on unseen opponent policies; next-action prediction against self-play can otherwise reward memorizing habits that do not transfer. Use a ≥100M RL fork rather than expecting a decisive 30M result.
- evidence check: The 21-token memoryless observation is correctly described. `g9q-33` concerned own pre-Tera visibility and `dg-09` a speed/item filter, so neither closes this proposal. `dg-08` establishes a length correlation, not that missing history causes it.
- better kill test: Require history gains over both observation-only and shuffled-history probes on battle- and opponent-disjoint data, then 4,000 pairs after 100M steps.
- my estimate of the effect: 0 to +0.9 points vs Foul Play @200k.
- rank among critiqued proposals: 4

### critique of B5: Move PPO toward its measured gradient-noise scale
- verdict: PROMISING-IF-FIXED
- fatal flaws: The implementation arithmetic is wrong: four current 2,048-sample microbatches produce 8,192 samples, not 16,384.
- fixable flaws and the fix: Use eight 2,048 microbatches or four 4,096 microbatches. Keep lr fixed initially. A 16,384 batch remains roughly 12–43× below the estimated 2–7×10⁵ noise scale, so this is a directional test, not “matching” the critical batch. Do not require clipping coefficient ≥0.7 as an absolute success condition; improved independent-half gradient agreement is the relevant gate.
- evidence check: `dg-06` supports the stated 50–170× underestimate at batch 4,096 and permanent clipping. `g9q-34` establishes futility, not its cause. Prior lr, entropy, bf16, and seed arms did not test batch averaging.
- better kill test: Measure independent-half cosine/coherence and realized clipping over at least 24 fresh rollouts; then run unchanged-lr treatment and control for 100M steps before any lr arm.
- my estimate of the effect: 0 to +1.0 points vs Foul Play @200k.
- rank among critiqued proposals: 2

### critique of C1: Repair PPO’s noise scale before spending another billion steps
- verdict: DUPLICATE
- fatal flaws: This duplicates B5’s central intervention while additionally coupling batch size with lr, preventing attribution. Its own acknowledgement does not repair that experimental confound.
- fixable flaws and the fix: Adopt B5’s unchanged-lr-first design; test lr=1.4e-4 only as a separately pre-registered arm after the batch-only result. Eight 2,048 microbatches correctly produce 16,384. “Noise scale repaired” remains overstated because 16,384 is still far below `dg-06`’s estimated critical batch.
- evidence check: `dg-06` and `g9q-34` numbers are accurate. Earlier `g9q-21/29/31` gains make the plateau real but do not identify gradient noise as the binding constraint. Adam’s effective update geometry and fourfold fewer optimizer steps can negate cleaner gradients.
- better kill test: C1’s frozen-rollout reference-gradient MSE test is useful; add independent-half cosine and run batch-only first. Retain the cooled 4,000-pair Stage 1 gate.
- my estimate of the effect: −0.2 to +1.0 points vs Foul Play @200k.
- rank among critiqued proposals: 5

### critique of C2: Use an asymmetric simulator-state critic as a control variate
- verdict: DUPLICATE
- fatal flaws: This substantially duplicates A3 but omits A3’s advantage-RMS matching. Consequently, reduced gradient variance could merely reflect smaller advantage scaling—effectively an undocumented lr change.
- fixable flaws and the fix: RMS-match private and public advantages before any variance comparison. Require independent-half gradient cosine improvement, not variance trace alone, and unit-test zero actor-gradient flow from privileged inputs and exclusion of current/future opponent actions.
- evidence check: P4 is indeed described as prepared but unrun. `dg-06` supports low coherence but does not show that hidden-state variance dominates score-weighted policy-gradient noise. Jaxcalibur’s determinized search is not evidence that a privileged training baseline will help PPO.
- better kill test: On identical actions and returns, require ≥20% variance reduction plus ≥25% independent-half cosine improvement at fixed advantage RMS. Brier/log-loss is secondary; then run the 100M paired fork.
- my estimate of the effect: 0 to +0.7 points vs Foul Play @200k.
- rank among critiqued proposals: 6

### critique of C3: Make lookahead2 information-consistent instead of merely deeper
- verdict: DUPLICATE
- fatal flaws: The central repair duplicates B1; C3 additionally bundles action-dependent truncation, violating single-variable isolation. “Whole-tree” information consistency is also overstated when depth remains unchanged.
- fixable flaws and the fix: Strip truncation from the first experiment and test it only after the opponent-view repair. Replace arbitrary activity thresholds with posterior calibration and private-attribute invariance. Report equal-leaf first; equal-wall-clock is a secondary deployment measure.
- evidence check: `ns-20`, `ns-25`, and `la2-len1` are quoted accurately. Nevertheless, `ns-25` only rejects buying ≥3–4 points through extra leaves, and `la2-len1` is post hoc and underpowered. Neither identifies clairvoyant replies as the cause.
- better kill test: Use B1’s private-counterfactual design plus held-out reverse-posterior log-loss. Require equal-leaf improvement over 4,000 pairs against `cd@2030` and varied frozen opponents; use equal-time only to quantify deployment cost.
- my estimate of the effect: +0.1 to +1.1 points vs Foul Play @200k.
- rank among critiqued proposals: 3

### critique of C4: Close the loop between auxiliary beliefs, observations, and damage features
- verdict: RULE-BREAK
- fatal flaws: This bundles recurrent belief state, pre-reveal Tera supervision, removed-item semantics, and replacement of damage marginals. That violates the one-change-at-a-time rule and makes any result unattributable.
- fixable flaws and the fix: Split into: (i) item/Tera supervision corrections, (ii) detached recurrent posterior read-back, and (iii) posterior-conditioned damage features. Each needs its own gate. Holding out entire species is unnecessary and potentially measures embedding generalization rather than recurrence; battle- and opponent-disjoint splits are sufficient.
- evidence check: `dg-09` and `g9q-33` do not close recurrence, but neither do they support it. Auxiliary predictions being discarded creates an opportunity, not evidence of a plateau mechanism. Self-reinforcing detached posterior errors are a serious risk.
- better kill test: First test recurrence alone on held-out battles with a nonrecurrent learned-update baseline, posterior calibration, and shuffled-history control. Only if it passes should damage coupling receive a separate offline and RL test.
- my estimate of the effect: −0.3 to +0.8 points vs Foul Play @200k.
- rank among critiqued proposals: 9

### critique of C5: Test depth under RL by function-preserving expansion of the plateaued net
- verdict: WEAK
- fatal flaws: The Stage 0 identity and nonzero-gradient checks verify implementation, not the capacity hypothesis. A 120M null would be uninformative because zero-initialized blocks may learn slowly; a positive result could merely reflect altered optimization.
- fixable flaws and the fix: Defer this until optimization, critic, and information-set gates fail. Verify identity in evaluation mode and inspect block utilization, but do not pretend those checks falsify depth. If run, compare equal-transition and equal-compute controls and require a learning-curve advantage before 120M.
- evidence check: The approximately 7.4M parameter estimate is plausible. `bn-01` tested width under BC and does not directly refute RL depth; conversely, Jaxcalibur’s 8.5M network does not support depth specifically. MissingNo.Zero’s 3M raw network reaching 66.7% is strong evidence that our parameter count is not obviously binding.
- better kill test: No cheap supplied test addresses capacity. Require an early deep-arm advantage in held-out return/policy loss and nonzero block usage before committing to the full RL comparison.
- my estimate of the effect: −0.2 to +0.4 points vs Foul Play @200k.
- rank among critiqued proposals: 10

## synthesis from Member A
- best roadmap (any member, including your own R1):
  1. **Run three independent Stage 0 gates in parallel.** A40: A1/B5 gradient geometry, including realized independent-half coherence and clipping, without touching G9q on A30. Benchmark slot: unify B1/C3 into the minimal opponent-view-only search repair with invariance and posterior-calibration tests. Data host: collect battle-disjoint data for A2/B2 and cheap A4 opponent-mix diagnostics. VM: implementation/unit tests only; no gen4 training launch.
  2. **Advance only passing gates.** A40: run one pre-registered optimization fork—prefer A1’s compute-neutral rollout/batch geometry, otherwise B5 batch-only at fixed lr—for 200M steps. Benchmark slot: run equal-leaf information-safe search over 4,000 mixed-opponent pairs. Keep these interventions unstacked.
  3. **Confirm actual transfer.** Any h2h winner receives a matched long-run control and then fixed-200k Foul Play evaluation; approximately 0.5× transfer means a +1.5 h2h result is only about +0.75 FP. Reject self-play-only gains.
  4. **Only afterward test B4 history or A2 public-value pooling in separate ≥100M forks.** Replicate confirmed mechanisms in gen4; defer B3, C4’s bundled design, and C5.
- what everyone missed: There is no decision-level error decomposition. All three members infer favored mechanisms from aggregate plateau and game-length correlations. Before more large forks, replay lost short games and classify states where alternative actions were available: policy-logit error, candidate-leaf ranking error, opponent-model error, or genuine uncertainty. Also, `la2-len1` is too underpowered to support the repeated claim that search cannot repair short games.
