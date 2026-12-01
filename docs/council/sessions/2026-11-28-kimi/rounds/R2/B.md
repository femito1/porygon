### critique of A1: Coherence-matched PPO batches that also relax pathological clipping
- verdict: PROMISING-IF-FIXED
- fatal flaws: None in gradient averaging itself. However, 32,768 remains 6–21× below the measured 2–7×10⁵ noise scale, while reducing optimizer updates per transition 8×. Fresh-rollout aggregation does not capture three-epoch staleness or PPO ratio clipping.
- fixable flaws and the fix: Compare 8,192/16,384/32,768 before committing; retain unchanged lr initially. Simulate complete epoch/minibatch layouts, not just independent gradient means. Do not spend 670M steps after merely passing a no-harm gate.
- evidence check: `dg-06` and `g9q-34` are cited correctly. The compute claim is not: treatment plus control over 200M transitions each requires ≥400M/5.6M ≈71 A40-hours before overhead; matched 670M arms require ≥239 hours, not 120–160.
- better kill test: One unchanged-lr 100M fork with sequential looks; KILL on harm, continue on inconclusive no-harm, and require ≥+1.5 h2h with CI above zero over 8,000 pairs at 200M before scaling.
- my estimate of the effect: −0.25 to +1.0 points vs Foul Play @200k.
- rank among critiqued proposals: 2

### critique of A2: Replace uniform critic pooling with visibility-aware attention pooling
- verdict: PROMISING-IF-FIXED
- fatal flaws: Outcome Brier improvement does not establish better candidate-leaf ordering or advantages. Going directly from calibration to a 200M PPO fork skips the cheapest causal test: replacing leaves while freezing policy and search.
- fixable flaws and the fix: Train freshly initialized mean and attention heads with identical data, targets, and optimization. First test the new critic in otherwise identical lookahead2; only then run PPO. Consolidate with B2 rather than funding both.
- evidence check: `model.py:437-440` and `dg-08` support diluted tactical readout. But `ns-25` and `la2-len1` used cd@805, not cd@2030. `dg-06`’s 3–4% gradient ratio rules out value swamping; it does not demonstrate weak value structure. The two-arm 200M cost is also ≥71 A40-hours before overhead.
- better kill test: Battle-bootstrapped Brier plus short-game calibration, followed immediately by 1,000-pair fixed-policy LA2 screening and 4,000–8,000 pairs if positive. Require no equal-leaf regression.
- my estimate of the effect: 0 to +0.75 raw; 0 to +1.25 with lookahead2.
- rank among critiqued proposals: 4

### critique of A3: Privileged-team critic as an unbiased policy-gradient control variate
- verdict: PROMISING-IF-FIXED
- fatal flaws: “Unbiased” is overstated for bootstrapped λ-returns, approximate critics, and clipped PPO; action independence protects the score-function baseline term, not the entire update. A fixed offline RMS scalar can become stale and silently alter effective learning rate.
- fixable flaws and the fix: Whitelist privileged fields, scale using a running statistic derived solely from public advantages, and unit-test zero actor gradients. Merge with C2: these are the same P4 experiment, not two independent arms.
- evidence check: P4 was prepared but untested; `dg-06` supports investigating variance, not the claim that privileged information will materially reduce it. A 25% relative cosine gain from coherence ≈0.005 could remain practically negligible.
- better kill test: Fit public and private heads on identical battle-disjoint data. Require absolute held-out coherence improvement and predicted critical-batch reduction, not merely relative variance thresholds. At 200M, use 8,000 pairs and require ≥+1.5 h2h before any 670M extension.
- my estimate of the effect: 0 to +0.75 points vs Foul Play @200k.
- rank among critiqued proposals: 3

### critique of A4: Replace the static frozen-opponent subsidy with variance-targeted historical PFSP
- verdict: WEAK
- fatal flaws: A cumulative Beta posterior is inappropriate for a changing learner: old wins remain counted after the learner improves. Recency weighting opponents does not refresh those posterior counts. The Stage-1 no-harm criterion can authorize a long run without evidence of gain.
- fixable flaws and the fix: Use discounted Beta counts with bounded effective sample size, and pre-specify behavior when fewer than ten opponents make the 10% cap feasible. Require positive h2h evidence before scaling.
- evidence check: `ns-30` correctly rules out easy exploitation, but says nothing favorable about curriculum resampling. The 64×128 design gives 8,192 pairs/16,384 games, but only very coarse per-opponent win estimates. Nothing in `g9q-34` identifies opponent mix rather than optimization as the plateau cause.
- better kill test: First reweight existing collector logs; evaluate only sparsely measured candidates. Proceed only if time-decayed estimates imply substantial mass reallocation. Then run 200M with a fixed non-FP generality suite and 8,000-pair positive-gain gate.
- my estimate of the effect: −0.25 to +0.5 points vs Foul Play @200k.
- rank among critiqued proposals: 7

### critique of C1: Repair PPO’s noise scale before spending another billion steps
- verdict: RULE-BREAK
- fatal flaws: Batch size and lr change together despite the one-change-at-a-time rule; Stage 0 cannot validate lr because gradient clipping occurs before lr. Also, 40,960/16,384 = 2.5 minibatches per epoch, leaving the three-epoch update scheme undefined.
- fixable flaws and the fix: Run unchanged-lr batch scaling first. Use batch 8,192 with rollout 40,960, or rollout 49,152 with batch 16,384. Test lr=1.4e-4 only as a subsequent independent arm.
- evidence check: `dg-06`, `g9q-04/05`, `g9q-09/10`, `g9q-20`, and `g9q-34` are represented accurately. But 16,384 remains roughly 12–43× below the estimated noise scale. An MSE reduction ≥2.5× is a weak gate when ideal independent averaging predicts approximately 4×.
- better kill test: Use the consolidated A1/B5 virtual-aggregation gate, including realized clipping and epoch staleness. Run one 100M no-harm fork, then demand ≥+1.5 h2h over 8,000 pairs at 200M.
- my estimate of the effect: 0 to +1.0 points vs Foul Play @200k.
- rank among critiqued proposals: 5

### critique of C2: Use an asymmetric simulator-state critic as a control variate
- verdict: DUPLICATE
- fatal flaws: This substantially duplicates A3/P4, with weaker controls. “Full simulator state” is unsafe unless future RNG, queued actions, and other future information are explicitly excluded. Fitting only the new private head against the incumbent public head confounds privileged information with extra supervised fitting and head capacity.
- fixable flaws and the fix: Whitelist currently hidden static information, retrain both comparator heads identically, and preserve the production BCE outcome target unless a separate target-change arm is intended.
- evidence check: The stated “same clipped λ-return targets” conflicts with the documented `vf 0.5 BCE` recipe. `dg-06` supports variance diagnosis but not expected effect size. ExIt failures `ns-27/28/33/34` are genuinely unrelated.
- better kill test: Execute A3’s common gate once: paired gradients on identical minibatches, independent train/test battles, absolute coherence improvement, explicit leakage tests, and public-RMS-matched advantages. Do not fund a separate 100M C2 fork.
- my estimate of the effect: 0 to +0.5 points vs Foul Play @200k.
- rank among critiqued proposals: 6

### critique of C3: Make lookahead2 information-consistent instead of merely deeper
- verdict: PROMISING-IF-FIXED
- fatal flaws: It bundles two changes: opponent-view beliefs and adaptation truncation below likelihood 0.65. The latter may truncate most branches in many-action states. Independent belief sampling also adds variance unless replies are shared/averaged over common opponent information sets.
- fixable flaws and the fix: First repair one-ply opponent information only, using B1’s shared-information-set replies. Calibrate the opponent-facing posterior before search; test truncation separately afterward.
- evidence check: `ns-20`, `ns-25`, `ns-32`, `g9q-32`, and `la2-len1` numbers are correct. However, flat deepening and negative short-game deltas are consistent with weak leaves or search-policy errors too; they do not identify information leakage uniquely.
- better kill test: Permute only our private attributes within fixed public histories, measure reply TV/action flips, and score opponent-view belief calibration. Screen repaired search in 1,000 pairs, then require ≥+1.5 h2h with CI above zero over 4,000–8,000 pairs at equal leaves and equal time.
- my estimate of the effect: −0.5 to +1.5 points vs Foul Play @200k.
- rank among critiqued proposals: 1

### critique of C4: Close the loop between auxiliary beliefs, observations, and damage features
- verdict: RULE-BREAK
- fatal flaws: One arm changes recurrent read-back, pre-Tera supervision, removed-item representation, and `damage.py`. Any result is unattributable. Detachment stops gradient flow, not across-turn posterior error lock-in. Combined item/ability/move log-loss can be dominated by already revealed or easy attributes.
- fixable flaws and the fix: Sequence them: labels/item fidelity → public-history representation → detached recurrent read-back → damage-feature substitution. Score only unrevealed attributes, stratified by turn and reveal event, with calibration.
- evidence check: `dg-09` killed a particular speed/unlocked filter, not learned recurrence; `g9q-33` concerned own pre-Tera visibility. Thus this is not refuted, but neither result supplies positive evidence for the bundle.
- better kill test: Start with B4’s cheaper next-action and residual-return probes. Require incremental unrevealed-set log-loss and next-action gains over history-only inputs before training RL. Freeze `damage.py` until a separate offline damage-decision gate passes.
- my estimate of the effect: 0 to +0.75 points vs Foul Play @200k.
- rank among critiqued proposals: 8

### critique of C5: Test depth under RL by function-preserving expansion of the plateaued net
- verdict: WEAK
- fatal flaws: Zeroed residual outputs are identity-preserving only for the appropriate pre-LN/residual formulation; post-block normalization can still change the function. More fundamentally, 120M noisy PPO steps cannot distinguish “depth useless” from “inserted blocks learn too slowly,” making the expensive negative result largely uninformative.
- fixable flaws and the fix: Verify exact architecture identities, reset/rebuild optimizer state identically in both arms, and require an offline representational win before RL. Match deployment inference cost explicitly because depth doubles block compute.
- evidence check: `bn-01` was BC-only and wider, so it does not refute RL depth. Conversely, MissingNo.Zero’s 3M result and Jaxcalibur’s search gains are not evidence that adding layers repairs this plateau. Nothing links depth to `dg-06`, `dg-08`, or information consistency.
- better kill test: On fixed self-play action/return and tactical next-exchange data, compare expanded and four-layer networks at matched optimization. Require held-out and tactical gains before any fork; otherwise stop.
- my estimate of the effect: −0.25 to +0.5 points vs Foul Play @200k.
- rank among critiqued proposals: 9

## synthesis from Member B
- best roadmap (any member, including your own R1):
  1. **Run all cheap gates in parallel, without touching A30/G9q.** A40: consolidate A1/C1/B5 into one virtual-aggregation study using legal minibatch geometry and unchanged lr; then run the shared A3/C2 privileged-variance gate. VM T4: run A2/B2’s frozen-trunk critic comparison. Benchmark CPUs: run B1/C3’s private-attribute permutation and opponent-posterior calibration. Data host A16: prepare 8,000-pair powered evaluations and archived-harness sensitivity checks.
  2. **Promote only gated mechanisms.** A40 runs one batch-only fork, not three duplicates: 100M sequential no-harm screen, then 200M before any lr arm. Benchmark slot tests B1-style one-ply information repair first, without 0.65 truncation; A2/B2 leaf replacement follows only if its offline gate passes. No privileged PPO fork queues ahead of a failed batch experiment merely to occupy the GPU.
  3. **Use consistent adoption decisions.** Require ≥+1.5 h2h with paired CI above zero over 8,000 pairs before long training extensions, plus a fixed non-FP opponent suite. Confirm search changes at both equal leaves and equal time. Use fixed-200k Foul Play as final validation, not as the sole detection instrument.
  4. **Defer A4, C4, and C5.** They have weaker causal links, bundled mechanisms, or uninformative negative outcomes. Reconsider only after the optimization, information-set, and value-readout experiments report.
- what everyone missed: **The short RL forks are badly calibrated to the historical learning slope and measurement floor.** `g9q-29/31` gained only about two h2h points over 545–680M steps, yet several proposals demand a 52% result after 100–120M. Predicted FP gains of +0.25–0.5 correspond to roughly +0.5–1 h2h under measured ≈0.5× transfer—near or below resolution. Meanwhile A1/A2/A3/A4 accept mere no-harm for scale-up. Without a common sequential design, positive-control/sensitivity check, and larger h2h samples, the council will systematically produce false negatives, false promotions, and misleading comparisons between recipes rather than identifying mechanisms.
