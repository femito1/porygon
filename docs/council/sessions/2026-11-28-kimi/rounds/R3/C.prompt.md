# Porygon Adversarial Council — Round 3: Rebuttal, Revision & Final Commitment (Member C)

**TOKEN BUDGET RULE (CRITICAL):** Your internal reasoning and final answer share a hard 16,384-token limit. Keep internal thinking brief and structured (under ~3,000 reasoning tokens) so your entire markdown response finishes cleanly in ONE pass without truncation.
**EXECUTION RULE (CRITICAL):** Do NOT invoke any tools (no shell, no file reads, no web search). All verified repository facts, code details, Session 1 verdicts, and `results.csv` rows you need are already embedded below. Answer directly in ONE complete, rigorous response. Do not modify any file.

You are **Member C** (Adversarial Systems, Hidden-Bottleneck & Paradigm-Shift Contrarian).
Below are your Round-1 proposals, the brutal critiques from the other two members, and their Round-1 proposals.

For EACH of your Round-1 proposals, decide with ruthless scientific honesty:
- **KEEP** (the critiques are wrong — rebut point-by-point with evidence/math),
- **REVISE** (the core idea survives, and you concretely fix every valid flaw and tighten the kill test), or
- **WITHDRAW** (the critics killed it — defending a dead idea wastes days of GPU compute; withdraw cleanly).

You may also **ADOPT & IMPROVE ONE** proposal from another member if it beats yours (credit its id).
Finally, provide your **FINAL TOP 3 HIGH-VALUE ROADMAP** (across ALL surviving ideas from any member) to make Porygon #1 in the world.

**Output format — ONLY the following markdown, nothing else:**

```markdown
## C<n>: <title> — KEEP | REVISE | WITHDRAW
- response to critiques: <point by point, citing row ids / math / code>
- revised proposal: <if KEEP or REVISE: concise updated fields — lever, generations, mechanism, predicted effect (range vs FP @200k), cost, sharp kill test (Stage 0 + Stage 1 with n and exact GO/KILL rule), scale-up if GO. Omit entirely if WITHDRAW.>
```

Optionally:
```markdown
## adopted: <other member's id> (improved)
- why it beats alternatives: <...>
- improved design & kill test: <...>
```

End with:
```markdown
## Member C Final Top 3 World-#1 Roadmap
1. <id/title> — <expected gain, kill-test cost/timeline, why #1>
2. <id/title> — <expected gain, kill-test cost/timeline, why #2>
3. <id/title> — <expected gain, kill-test cost/timeline, why #3>
```
`MEMBER C FINAL TOP PICK: <id> — <one crisp sentence>.`

---
## Your Round-1 Proposals
## C1: Repair PPO’s noise scale before spending another billion steps
- lever: training/optimization
- generations: both; test gen9 first, then port to gen4
- mechanism: In `train.py`, change the coherent PPO noise-scale unit from `batch_size=4096, lr=7e-5` to `batch_size=16384, lr=1.4e-4`, using eight accumulated `micro_batch=2048` gradients. Keep the 40,960-transition rollout, three epochs, clipping, entropy, opponents, and all model inputs unchanged. The square-root learning-rate scaling is part of one pre-registered noise-scale intervention, not an independent schedule arm. I infer that tiny, high-variance minibatches plus permanent global-norm clipping make update magnitude depend largely on gradient noise; continued sampling then rehearses near-noise rather than resolving the plateau.
- evidence for: `dg-06` measured policy-gradient coherence ≈0.005, implying a critical batch of roughly 2–7×10⁵ transitions, clipping in 100% of minibatches, and clipping coefficient ≈0.4. `g9q-34` measured 49.8% for 2700M versus 2030M over 1,200 pairs, despite earlier improvements in `g9q-21`, `g9q-29`, and `g9q-31`.
- evidence against / prior attempts: G9r changed time-dependent learning-rate annealing (`g9q-04`, `g9q-05`), G9t changed GAE λ (`g9q-09`, `g9q-10`), and bf16 changed numerics (`g9q-20`); none increased batch noise averaging. Large batches can instead reduce useful update count, and Adam does not universally obey square-root scaling.
- predicted effect: +0.5–2.0 points vs Foul Play @200k if noise is the binding constraint; approximately zero if the plateau is representational.
- cost: about 40 A40 GPU-hours for two 105M-step branches, 8–12 CPU diagnostic hours, 2–3 engineering days; no risk to G9q until promotion.
- kill test: **Stage 0:** freeze eight 40,960-transition rollouts. Against each full-rollout reference gradient, measure 4,096- versus 16,384-sample gradient MSE, cosine error, and clipping coefficients. Proceed only if MSE falls ≥2.5× on at least six rollouts and median clipping coefficient improves ≥1.5× or clipping becomes inactive; otherwise KILL. **Stage 1:** fork control and noise-scale arms from the same latest non-cooled checkpoint for 100M steps plus identical 5M cooldowns. Compare cooled nets with **n=4,000 duplicate pairs**. GO only at mean ≥52.0% and paired lower 95% bound >50%; otherwise KILL, including any instability requiring rollback.
- scale-up if GO: continue the winning noise-scale arm for 300M G9q steps, then evaluate 1,000 fixed-200k Foul Play pairs and challenge non-FP opponents.
- failure modes / confounds: batch and learning rate move together by design, so a win would require a small follow-up factorial to attribute causality. A positive result at 2.857B steps need not imply optimal early-training hyperparameters.

## C2: Use an asymmetric simulator-state critic as a control variate
- lever: network/architecture
- generations: both
- mechanism: Add a separate privileged critic `V_priv(sg(trunk), z_full)` whose learned CLS attention-pools field and Pokémon tokens and receives exact hidden sets, items, abilities, moves, and Tera types available in fastenv, but never the opponent’s current action. Keep the existing public value head and its deployment/search path untouched. Train both critics on the same clipped λ-return targets, but compute the actor’s GAE advantages with `V_priv`; stop gradients through the trunk so privileged information cannot enter the policy representation. This replaces the noisy public baseline with a lower-variance counterfactual baseline rather than teaching the actor hidden information.
- evidence for: `dg-06` shows extremely low minibatch coherence while value-trunk gradient is only 3–4% of policy-trunk gradient. That supports a variance/control-variate intervention, not MissingNo.Zero’s value-swamping diagnosis. The current public head’s uniform `mons_t.mean(1)` also discards slot and information structure. Jaxcalibur’s search samples hidden worlds precisely because hidden-set uncertainty materially changes value.
- evidence against / prior attempts: Session 1 P4 prepared but never ran this experiment. `dg-06` rules out a large value-gradient interference problem, so better value accuracy alone may not help. Unlike the failed ExIt-LA2 targets (`ns-27`, `ns-28`, `ns-33`, `ns-34`), no search policy or completed-Q target is distilled.
- predicted effect: +0.25–1.5 points vs Foul Play @200k, primarily through faster and less noisy policy improvement; zero is plausible if hidden-state variance is mostly irreducible.
- cost: roughly 42 A40 GPU-hours including control and cooldowns, 2 GPU-hours for diagnostics, 2–3 engineering days; negligible deployment risk because the privileged head is discarded.
- kill test: **Stage 0:** log **2M transitions** with full simulator state, split train/test by battle, and fit only the private head on a frozen trunk. Require ≥10% lower held-out win-probability log-loss than the public critic and ≥15% lower paired empirical policy-gradient variance on identical minibatches; failing either threshold means KILL. **Stage 1:** run private-baseline and unchanged-control forks for 100M steps plus 5M cooldowns. With **n=4,000 duplicate pairs**, GO only at mean ≥52.0% and lower 95% bound >50%; otherwise KILL.
- scale-up if GO: train G9q for another 300M steps, retain the public critic for `LeafEncoder`, and independently test masked attention pooling for the public critic.
- failure modes / confounds: privileged values can be more accurate yet poorly centered as action-independent baselines. Accidental leakage through trunk gradients, opponent-action inputs, or bootstrap-state logging would invalidate the experiment and must be unit-tested.

## C3: Make lookahead2 information-consistent instead of merely deeper
- lever: search
- generations: both
- mechanism: In `lookahead2.solve_bayes`, prevent the simulated opponent from conditioning replies on our exact unrevealed team, moves, item, or Tera. Construct an opponent-view posterior from only our public reveal history; sample the opponent’s belief about us independently of the actual world used for our evaluation. After an unrevealed switch/Tera or our action with opponent-view likelihood below 0.65, truncate opponent adaptation for that branch and sample its next reply from a frozen opponent-view prior. Our information-set sharing, K=8 worlds, RM+ solve, leaf network, and depth remain unchanged. This removes an impossible information advantage that can make every candidate look punishable.
- evidence for: Lookahead2 adds only +1.3 [−2.7, +5.3] in `ns-20`, approximately +0.8 unpaired across `ns-32` and `g9q-32`, and its short-game delta is −3.0 ±7.7 in `la2-len1`. Fourfold deepening is flat at 51.72% in `ns-25`, consistent with an information-structure error that additional leaves cannot repair. Jaxcalibur explicitly truncates opponent search after surprising or revealing actions.
- evidence against / prior attempts: `ns-25` and `ns-21` changed search amount, not opponent information. Withdrawn A4 changed root reply weighting; parked P7 concerned reveal-aware leaves. Untested P6 is contained here, but the new mechanism is action-dependent, whole-tree information consistency rather than a prior tweak.
- predicted effect: +0.5–2.0 points vs Foul Play @200k, with potentially more against adaptive nets if private-information leakage currently suppresses profitable switches, setup, and Tera.
- cost: 4–6 engineering days, roughly 20 CPU-hours for replay diagnostics, and 20–30 benchmark-slot T4/CPU-wall hours; no training risk to G9q.
- kill test: **Stage 0:** record **5,000 lookahead2 decisions** against varied self-play and frozen opponents. Re-solve with true-private and opponent-view beliefs. Require opponent replies to change on ≥15% of examined nodes and our root action to flip on ≥8% of decisions; otherwise KILL. **Stage 1:** compare old and information-safe search at equal wall-clock budget in **n=4,000 duplicate pairs** using `cd@2030`. GO only at mean ≥52.0% and lower 95% bound >50%; then confirm with 1,000 Foul Play pairs.
- scale-up if GO: deploy behind a flag, rerun short/long stratification, and only then revisit selective deepening.
- failure modes / confounds: an overconfident reverse posterior can be worse than omniscience. Equal-time comparisons may reduce worlds or leaves; report both equal-time and equal-leaf sensitivity runs to separate information gains from throughput loss.

## C4: Close the loop between auxiliary beliefs, observations, and damage features
- lever: inputs/belief
- generations: both
- mechanism: Turn the auxiliary heads into an explicit recurrent belief state. Carry each opposing slot’s detached item/ability/move/Tera posterior into the next turn, embed it beside that slot’s token, and update it from public reveals plus multi-turn speed and damage-roll evidence. Supervise `aux_tera` with the true simulator Tera type before revelation, and add an explicit removed/empty item state. Feed the same posterior into `damage.py`, replacing the static October-library marginal used there. Use per-side encoder routing for frozen opponents. No history-token stack or backpropagation through time is needed initially.
- evidence for: The present network has neither history tokens nor recurrent belief; auxiliary predictions are discarded after training, `aux_tera` is unsupervised before Tera, removed items become unknown, and `damage.py` therefore consumes less evidence than `search.convert`. Jaxcalibur carries item/ability beliefs recurrently and injects damage matchups derived from fresh predictions.
- evidence against / prior attempts: `dg-09` killed a speed-order plus unlocked-posterior filter, not recurrent learned beliefs, pre-Tera supervision, or coupled damage features. `g9q-33` parked own pre-Tera type visibility at only 30M steps; it did not test opponent belief recurrence. F1/F2 remain untested.
- predicted effect: +0.5–2.0 points vs Foul Play @200k, especially through better switch/damage decisions; a null result remains likely if set uncertainty is already well marginalized by the transformer.
- cost: 5–7 engineering days, about 45–55 A40 GPU-hours for two training arms, and 3–5 GPU-hours for offline fitting/evaluation; moderate encoder-regression risk, isolated on A40.
- kill test: **Stage 0:** collect **20,000 complete on-policy battles**, holding out entire battles and species. Require the recurrent posterior to improve combined item/ability/move log-loss ≥5% and pre-reveal Tera Brier score ≥10% over the current static posterior, without ECE worsening by >0.005 or damage MAE worsening by >0.1 percentage point; otherwise KILL. **Stage 1:** run belief-recurrence and control forks for 100M steps plus cooldown. With **n=4,000 duplicate pairs**, GO only at mean ≥52.0% and lower 95% bound >50%.
- scale-up if GO: continue 300M steps, then test 1,000 Foul Play pairs and frozen-net/human-replay opponents separately.
- failure modes / confounds: posterior errors can self-reinforce across turns, and stale set libraries can masquerade as recurrence failure. Use posterior smoothing and calibration audits; keep the library fixed during this experiment to avoid confounding recurrence with distribution refresh.

## C5: Test depth under RL by function-preserving expansion of the plateaued net
- lever: network/architecture
- generations: both; gen9 first
- mechanism: Change only `n_layers=4` to `n_layers=8`, retaining `d_model=256`, `ffn_mult=1`, heads, inputs, and training recipe. Warm-start from the latest G9q state: insert four copied transformer blocks and zero-initialize each inserted block’s attention-output and FFN-output projections, making every inserted residual block initially an identity. This yields approximately 7.4M trainable parameters and tests whether depth unlocks improvement without sacrificing 2.857B steps of learned behavior.
- evidence for: The only larger-capacity result, `bn-01`, tested a 2× wider BC model under a 12M-decision data limitation, not depth under RL. `ns-30` found that a 100M-step exploiter scored only 50.47% against frozen `cd@1350`, so no obvious policy blind spot explains the plateau. Jaxcalibur’s raw 8.5M-parameter network and substantial search gains show the competitiveness of this general parameter scale.
- evidence against / prior attempts: MissingNo.Zero’s roughly 3M-parameter raw net reached 66.7% vs Foul Play, strong evidence that parameter count alone is insufficient. `bn-01` therefore remains a warning, and this proposal is last because optimization or belief defects may fully explain `g9q-34`.
- predicted effect: 0–1.5 points vs Foul Play @200k; upside beyond that requires depth to relieve a genuine representational bottleneck rather than merely slow optimization.
- cost: approximately 50–60 A40 GPU-hours for deep and control 120M-step branches plus cooldowns, 2 engineering days, and modest inference overhead; no risk to G9q until promotion.
- kill test: **Stage 0:** verify maximum initial policy/value logit difference below 1e-6 over eight frozen rollouts. After a 2M-step diagnostic fork, require inserted-block gradient norms ≥1% of existing-block norms and no entropy, KL, or clipping instability; otherwise KILL. **Stage 1:** compare deep and four-layer control after 120M steps plus identical cooldowns using **n=4,000 duplicate pairs**. GO only at mean ≥52.0% and lower 95% bound >50%; otherwise KILL.
- scale-up if GO: continue the deep branch for 300M steps, benchmark raw and lookahead2 variants against Foul Play, and only then consider `ffn_mult=2` as a separate arm.
- failure modes / confounds: zero-initialized residual blocks may learn too slowly for 120M steps, while a loss would not disprove depth from BC initialization. Any win could reflect additional optimization capacity rather than useful hierarchical representations; inspect inserted-block activation and ablate each block before scaling further.

MEMBER C TOP PICK: C1 — it directly targets the two measured optimization pathologies in `dg-06` with a cheap falsification gate before risking another plateaued billion-step run.

---
## Critiques of Your Proposals (+ Rival Syntheses)
## Critiques from Member A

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

## synthesis from Member A
- best roadmap (any member, including your own R1):
  1. **Run three independent Stage 0 gates in parallel.** A40: A1/B5 gradient geometry, including realized independent-half coherence and clipping, without touching G9q on A30. Benchmark slot: unify B1/C3 into the minimal opponent-view-only search repair with invariance and posterior-calibration tests. Data host: collect battle-disjoint data for A2/B2 and cheap A4 opponent-mix diagnostics. VM: implementation/unit tests only; no gen4 training launch.
  2. **Advance only passing gates.** A40: run one pre-registered optimization fork—prefer A1’s compute-neutral rollout/batch geometry, otherwise B5 batch-only at fixed lr—for 200M steps. Benchmark slot: run equal-leaf information-safe search over 4,000 mixed-opponent pairs. Keep these interventions unstacked.
  3. **Confirm actual transfer.** Any h2h winner receives a matched long-run control and then fixed-200k Foul Play evaluation; approximately 0.5× transfer means a +1.5 h2h result is only about +0.75 FP. Reject self-play-only gains.
  4. **Only afterward test B4 history or A2 public-value pooling in separate ≥100M forks.** Replicate confirmed mechanisms in gen4; defer B3, C4’s bundled design, and C5.
- what everyone missed: There is no decision-level error decomposition. All three members infer favored mechanisms from aggregate plateau and game-length correlations. Before more large forks, replay lost short games and classify states where alternative actions were available: policy-logit error, candidate-leaf ranking error, opponent-model error, or genuine uncertainty. Also, `la2-len1` is too underpowered to support the repeated claim that search cannot repair short games.
## Critiques from Member B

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

## synthesis from Member B
- best roadmap (any member, including your own R1):
  1. **Run all cheap gates in parallel, without touching A30/G9q.** A40: consolidate A1/C1/B5 into one virtual-aggregation study using legal minibatch geometry and unchanged lr; then run the shared A3/C2 privileged-variance gate. VM T4: run A2/B2’s frozen-trunk critic comparison. Benchmark CPUs: run B1/C3’s private-attribute permutation and opponent-posterior calibration. Data host A16: prepare 8,000-pair powered evaluations and archived-harness sensitivity checks.
  2. **Promote only gated mechanisms.** A40 runs one batch-only fork, not three duplicates: 100M sequential no-harm screen, then 200M before any lr arm. Benchmark slot tests B1-style one-ply information repair first, without 0.65 truncation; A2/B2 leaf replacement follows only if its offline gate passes. No privileged PPO fork queues ahead of a failed batch experiment merely to occupy the GPU.
  3. **Use consistent adoption decisions.** Require ≥+1.5 h2h with paired CI above zero over 8,000 pairs before long training extensions, plus a fixed non-FP opponent suite. Confirm search changes at both equal leaves and equal time. Use fixed-200k Foul Play as final validation, not as the sole detection instrument.
  4. **Defer A4, C4, and C5.** They have weaker causal links, bundled mechanisms, or uninformative negative outcomes. Reconsider only after the optimization, information-set, and value-readout experiments report.
- what everyone missed: **The short RL forks are badly calibrated to the historical learning slope and measurement floor.** `g9q-29/31` gained only about two h2h points over 545–680M steps, yet several proposals demand a 52% result after 100–120M. Predicted FP gains of +0.25–0.5 correspond to roughly +0.5–1 h2h under measured ≈0.5× transfer—near or below resolution. Meanwhile A1/A2/A3/A4 accept mere no-harm for scale-up. Without a common sequential design, positive-control/sensitivity check, and larger h2h samples, the council will systematically produce false negatives, false promotions, and misleading comparisons between recipes rather than identifying mechanisms.
---
## Other Members' Round-1 Proposals (for optional adoption / final roadmap)
## Round-1 Proposals of Member A

## A1: Coherence-matched PPO batches that also relax pathological clipping
- lever: training/optimization
- generations: both
- mechanism: Scale `batch_size` and rollout length together **8×**: 4,096→32,768 and 40,960→327,680 transitions. Keep `micro_batch=2048` using 16-way **mean** accumulation, `n_epochs=3`, ten minibatches/epoch, lr `7e-5`, `max_grad_norm=0.5`, and every loss coefficient unchanged. This preserves three passes per transition and total gradient-eval FLOPs, while giving each optimizer step 8× more independent experience. Because clipping currently rescales almost every noise-dominated gradient to the same norm (`dg-06`), averaging before clipping should simultaneously improve direction and reduce clipping frequency. I infer that fixed-norm, low-coherence updates behave partly like a random walk and explain why another 670M steps produced `g9q-34`’s 49.8%, despite earlier gains in `g9q-29/31`. This is not equivalent to simply raising lr: it improves the signal-to-noise ratio while leaving the nominal trust region untouched.
- evidence for: `dg-06` measures coherence ≈0.005, critical batch ≈2–7×10⁵, and clipping in 100% of minibatches with coefficient ≈0.4. `g9q-34` shows futility at 2.7B steps. MissingNo.Zero’s smaller 3M network reaching 66.7% versus our 60.8% (`g9q-32`) argues against capacity being the first binding constraint.
- evidence against / prior attempts: Wang lr annealing (`g9q-04/05`) changed learning rate, not gradient noise; bf16 (`g9q-20`) and EMA weights (`v2g9-18`) likewise do not average gradients before clipping. The failed GAE arm (`g9q-09/10`) changed advantage temporal weighting, not minibatch geometry.
- predicted effect: **+0.75 to +2.5 points** raw versus Foul Play @200k after a full-length fork; plausible additional lookahead2 benefit through a better policy, but not claimed separately.
- cost: Stage 0: 4–8 A40 GPU-hours, one engineering day. Stage 1: approximately 45–65 A40 GPU-hours for 200M steps. Full 670M comparison: roughly 120–160 A40 GPU-hours. No change to G9q until adoption.
- kill test: **Stage 0:** capture gradients from 24 fresh rollouts; stream dot products rather than storing all gradients. Simulate 8× mean accumulation. GO only if coherence reaches **≥0.025** and predicted clipping frequency falls **≤70%**; otherwise KILL this arm rather than compensating with lr. **Stage 1:** run 200M steps, cool both treatment and nearest same-step archived control for 5M under their respective recipes, then play **4,000 duplicate pairs**. KILL if the upper 95% CI is below 50%, treatment is unstable, or measured clipping remains ≥90%; otherwise this is only a no-harm gate, not proof of gain.
- scale-up if GO: Continue to the matched 2.700B-step comparison against `G9q-cd@2700`; require lower 95% CI >50% over 4,000 duplicate pairs, then confirm with 2,000 fixed-200k Foul Play pairs.
- failure modes / confounds: Eightfold fewer updates per decision may offset cleaner gradients; accumulated samples can be correlated within battles. Stage 0 therefore measures realized—not theoretical—coherence, and Stage 1 separates genuine learning gains from update-frequency harm.

## A2: Replace uniform critic pooling with visibility-aware attention pooling
- lever: network/architecture
- generations: both
- mechanism: Replace `mons_t.mean(1)` in `model.py:437-440` with a learned value-query cross-attention pool over the 12 mon tokens, concatenating `field_t`, own-active and opponent-active tokens, and the pooled roster representation. Mask padded/fainted entries, but retain unseen real opponents through their visibility features. Keep the shared trunk, `value_trunk_grad=1.0`, BCE target, and all policy/auxiliary losses unchanged. Uniform averaging dilutes active threats with fainted and unknown slots; attention lets the critic represent immediate tactical state separately from roster strength. I infer that this advantage/leaf-value aliasing contributes to the short-game deficit and weak search returns, rather than search depth alone being responsible.
- evidence for: The exact pooling limitation is present in `model.py:437-440`. `dg-08` shows 53.4% in short games versus 64.6% in long games; gen4 shows the same pattern in `v2g4-16`. Lookahead2’s short-game change is −3.0±7.7 (`la2-len1`), and fourfold deepening is flat (`ns-25`), consistent with leaf evaluation—not depth—being limiting. `dg-06` finds value-trunk gradient only 3–4% of policy gradient, so this targets weak value structure rather than MissingNo.Zero’s opposite value-swamping failure.
- evidence against / prior attempts: `ns-16/17` tested a small CPU NNUE on different poke-engine features, not the production transformer critic. `ns-25` changed search depth only. Privileged-critic P4 concerns training variance, whereas this changes the deployable public value function.
- predicted effect: **+0.3 to +1.5 points raw**, and **+0.5 to +2.0 for lookahead2**; these are alternative deployment effects, not additive promises.
- cost: Approximately 0.3M extra parameters, negligible inference cost. Stage 0: 6–10 A40 GPU-hours and 20 CPU-hours; Stage 1: 45–60 A40 GPU-hours; two engineering days. No G9q risk before adoption.
- kill test: **Stage 0:** train the existing mean-pool head and attention-pool head with equal budget on 2M frozen transitions, split strictly by battle. On held-out battles require **≥4% relative final-outcome Brier improvement overall, ≥8% among games ending <25 turns, and ≤1% degradation on long games**; otherwise KILL. **Stage 1:** 200M-step RL fork versus matched cooled control, **4,000 duplicate pairs**. KILL if upper 95% CI <50%; require the offline calibration gain to persist before scaling.
- scale-up if GO: Run the matched 670M comparison, then test raw and lookahead2 separately against Foul Play. Port only the winning value head to gen4 on the T4.
- failure modes / confounds: Better return fitting need not improve policy gradients; attention may overfit self-play value correlations. Battle-disjoint splitting and separate raw/search evaluations prevent those confounds.

## A3: Privileged-team critic as an unbiased policy-gradient control variate
- lever: training/optimization
- generations: both
- mechanism: Implement the prepared P4 design `V_priv(sg(trunk), z_opp)`, where `z_opp` contains the opponent’s exact static team, moves, item, ability, and Tera—but **no future RNG or unrevealed future actions**. Use `A_priv = λ-return − V_priv` solely for actor updates; retain the existing public value head for deployment and lookahead2 leaves. Because the baseline depends on the pre-action state but not the sampled action, the expected policy gradient remains unbiased. Stop-gradient prevents privileged information from leaking into the actor. Match public/private advantage RMS with one fixed scalar estimated offline so the intervention does not secretly become an lr change. This directly attacks gradient variance rather than hoping a larger network memorizes hidden-state uncertainty.
- evidence for: `dg-06` establishes exceptionally low policy-gradient coherence. P4 was prepared offline but never run. Self-play supplies exact privileged teams at no inference cost. MissingNo.Zero’s smaller-net result and our plateau (`g9q-34`) make variance reduction more plausible than capacity alone as the immediate bottleneck.
- evidence against / prior attempts: A2 changes public pooling and leaf evaluation; this proposal leaves both untouched. GAE λ=0.5 (`g9q-09/10`) altered bias/variance through temporal weighting, not state-independent-of-action information. `ns-30` tested exploitability of a frozen policy and says nothing about privileged-critic variance.
- predicted effect: **+0.3 to +1.25 points raw** versus Foul Play @200k, with any search gain arising indirectly through the improved policy.
- cost: Training-only critic parameters; no deployment inference overhead. Stage 0: 6–10 A40 GPU-hours; Stage 1: 45–60 A40 GPU-hours; two engineering days. Minimal G9q risk because actor inputs and public value remain unchanged.
- kill test: **Stage 0:** on 2M battle-disjoint transitions, compute minibatch policy gradients using identical actions and scores with public versus RMS-matched privileged advantages. GO only if held-out gradient variance trace falls **≥20%** and independent-half gradient cosine improves **≥25%**; otherwise KILL. Also verify zero actor-gradient flow from `z_opp`. **Stage 1:** 200M steps and **4,000 duplicate pairs** against matched cooled control; KILL on upper 95% CI <50%, PPO ratio instability, or a change in advantage RMS >5%.
- scale-up if GO: Extend to the 670M matched comparison before any stacking with A1 or A2. If successful, repeat the same Stage 0 gate in gen4 before allocating its slower T4 run.
- failure modes / confounds: Privileged value accuracy can look impressive without reducing score-weighted policy-gradient variance; hence cosine, not Brier alone, is the gate. Accidental recurrent/shared-gradient leakage would invalidate general-strength evaluation and must be tested explicitly.

## A4: Replace the static frozen-opponent subsidy with variance-targeted historical PFSP
- lever: data/league
- generations: both
- mechanism: Keep **49% current self-play and 5% baseline fixed**. Replace the combined 46% frozen/snapshot allocation with prioritized fictitious self-play over recent archived snapshots plus BC-P3/frozen-best. For opponent `i`, maintain a Beta posterior over the learner’s win probability `pᵢ`; sample with `wᵢ ∝ exp(−(pᵢ−0.45)²/(2×0.20²)) × 2^(−age/250M)`, cap any opponent at 10% of league mass, and refresh weights every 2.5M steps using collector outcomes. Per-side encoder routing remains mandatory. This preserves stable historical targets while removing low-signal games against opponents that have become too easy or too hard. I infer that a fixed 36% frozen subsidy can consume substantial rollout mass long after its curriculum value expires.
- evidence for: Current mix is 49/36/10/5. Self-play has zero game-length slope, while improvement versus previous checkpoints has vanished (`g9q-34`), making opponent-mix curriculum a plausible remaining source of weak learning signal. Snapshots already exist every 2.5M steps, so implementation requires no new opponent generation.
- evidence against / prior attempts: `ns-30` found that a 100M exploiter scored only 50.47% against frozen `cd@1350`; therefore this is **not** another blind-spot/exploitability proposal. It changes the distribution of training gradients and opponent difficulty. Withdrawn search-sparring A3 and colder-pool B3 used different opponent mechanisms and are not revived here.
- predicted effect: **+0.25 to +1.5 points** versus Foul Play @200k, with stronger expected transfer to unseen nets than a gain confined to self-play rankings.
- cost: Stage 0: about 16,000 evaluation games, under two GPU-Dojo hours plus 10 CPU-hours. Stage 1: 45–60 A40 GPU-hours; 1–2 engineering days. No G9q modification before the gate.
- kill test: **Stage 0:** measure 128 duplicate pairs per candidate for 64 candidates. KILL if PFSP would change **<25 percentage points** of total opponent mass or if fewer than 20% of current frozen/snapshot games lie outside `p∈[0.30,0.70]`; then the proposed inefficiency is not real. **Stage 1:** 200M fork, **4,000 duplicate pairs** against matched cooled control, plus a fixed historical/BC evaluation suite. KILL if upper h2h CI <50%, suite mean falls >1 point, or any single snapshot exceeds its sampling cap.
- scale-up if GO: Extend to 670M steps and confirm against both Foul Play and unseen frozen nets before gen4 transfer.
- failure modes / confounds: Win-rate targeting can cycle among non-transitive opponents or erase useful diversity. Recency weighting, caps, unchanged self-play/baseline fractions, and the fixed-suite kill criterion limit those risks.

MEMBER A TOP PICK: A1 — It directly attacks the measured 100%-clipping/0.005-coherence pathology with one compute-neutral batch-geometry change and a cheap falsification gate before another long run.


## Round-1 Proposals of Member B

## B1: Make the simulated opponent act on public information, not our private team
- lever: search
- generations: both; gate in gen9, then validate in gen4
- mechanism: In `lookahead2`, replace the per-world opponent reply with an opponent-information-set reply: `πₒ(b|Iₒ) = Σ_z q(z|Iₒ) πₒ(b|Iₒ,z)`, where `Iₒ` contains only public reveals and `z` resamples our unrevealed moves, item, ability, and Tera from the opponent-facing set posterior. Use the true sampled world for physics and leaf evaluation, but share opponent reply policies across worlds with identical `Iₒ`. Initially keep K=8, δ=0.0025, leaves, and forced-switch handling fixed. This removes clairvoyant responses to unrevealed Tera/coverage and correctly prices concealment. I infer this is a primary reason deeper search was flat: `deepen` computed the wrong Bayesian game more thoroughly rather than fixing its information structure.
- evidence for: Lookahead2 adds only +0.8 points over raw (`ns-32`, `g9q-32`), nothing in short games (`la2-len1`), and 4× deepening was flat (`ns-25`). Yet MissingNo.Zero gained 5.9 points from search in gen4, while Jaxcalibur gains +100–150 Elo using information-set search and opponent truncation. Our short-game deficit occurs specifically against search: 53.4% versus 64.6% in long games (`dg-08`), while gen4 search partly repairs the raw-net deficit (`v2g4-16`, `fp4-12`).
- evidence against / prior attempts: This overlaps the untested Session 1 P6, not its completion. Unlike `fpr-302877/-303472/-307076`, this is not more root PUCT/worlds/RM iterations; unlike `ns-25`, it changes opponent information, not leaf count. It is also not withdrawn C4: no Rust rewrite or CUDA leaf server is required.
- predicted effect: +0.5–2.5 points vs Foul Play @200k for repaired one-ply search; plausibly +1–4 additional points if it unlocks genuinely deeper search. Short games should benefit most because concealed coverage/Tera and immediate punishment matter most there.
- cost: 4–6 engineering days; Stage 0 ≈30 CPU-hours plus 4 T4-hours; internal search gate ≈12–48 benchmark-slot hours depending on early stopping. No G9q training risk.
- kill test: **Stage 0:** sample 2,000 gen9 and 2,000 gen4 decision states; construct eight counterfactuals per state permuting only our private attributes while holding public history fixed. Measure total variation in current opponent replies and how often opponent-view replies change our selected action. Proceed only if reply TV >0.05 on ≥5% of states **and** our action changes on ≥3%; otherwise KILL. **Stage 1:** 1,000 duplicate pairs against frozen `cd@1350` and BC-P3; continue only at Δ≥+2 h2h. Extend to 4,000 pairs; GO at Δ≥+1.5 with paired 95% CI above zero, otherwise KILL.
- scale-up if GO: Add open-loop depth-4 information-set nodes, sharing our nodes across worlds and truncating opponent expansion after unrevealed switches or actions below opponent-view probability 0.65. Test at matched 4,000-leaf budget against repaired one-ply search; this is mechanistically distinct from `ns-25`.
- failure modes / confounds: Our opponent-facing posterior may be worse than the current clairvoyant approximation; information-set sharing increases memory and runtime; conservative forced-switch `min` may still dominate errors. Internal gains require the measured ≈0.5× h2h-to-FP transfer (`g9q-21..32`).

## B2: Replace the diluted 12-mon mean with a dedicated critic readout
- lever: network/architecture
- generations: both
- mechanism: Replace `mons_t.mean(1)` in `model.py:437-440` with a learned critic-query attention pool: `v_in = [field_t ; own_active_t ; opp_active_t ; AttnPool(q, mons_t)]`. Keep the shared trunk, policy head, BCE target, and `tanh` parameterization unchanged. The present mean uniformly dilutes the active matchup across fainted, unseen, and healthy reserve tokens. A critic-specific readout can instead attend to active threats, immediate KO resources, and remaining reserves. Crucially, the first experiment changes only leaf/value evaluation: freeze policy and trunk, so any search gain is attributable to value quality rather than policy drift.
- evidence for: `dg-06` measured value-trunk gradient at only 3–4% of policy-trunk gradient, with global clipping active everywhere; I infer the weak readout further limits useful critic signal. Flat deepening (`ns-25`) and absent short-game lookahead gains (`la2-len1`) are consistent with inaccurate tactical leaves. MissingNo.Zero independently found value-path repair important, while ps-ppo uses separated actor/critic readouts.
- evidence against / prior attempts: Session 1 P4 concerns a privileged-team control-variate critic, not observational value readout. Failed NNUE students (`ns-16/17`) changed both representation and model class; this retains the v2 trunk and adds roughly 0.1M parameters. It does not repeat broader capacity or search-distillation attempts.
- predicted effect: +0.3–1.5 points vs Foul Play @200k for lookahead2 alone; +0.5–2.0 additional raw-net points only if the subsequent PPO fork improves advantages. The modest range reflects that better calibration need not improve candidate-leaf ranking.
- cost: 2 engineering days; ≈8 T4/A40 GPU-hours for collection and frozen-trunk training; search confirmation ≈24 benchmark-slot hours. No initial risk to G9q.
- kill test: **Stage 0:** collect 400,000 training and 80,000 held-out states from disjoint `cd@2030` self-play games. Freeze trunk and policy; train attention-pool and freshly trained mean-pool critics identically on final 0/1 outcomes. GO only if game-bootstrapped Brier loss improves ≥2% overall and ≥4% in games lasting <25 turns, with both 95% CIs excluding zero. KILL if either improvement is <1%; otherwise repeat once with doubled data before deciding. **Stage 1:** compare old/new leaves in otherwise identical lookahead2 over 4,000 duplicate pairs against `cd@1350` and BC-P3; require Δ≥+1.5 h2h and CI above zero.
- scale-up if GO: Run a 100M-step A40 PPO fork with the new critic, cooled against the equally advanced G9q control; confirm with 4,000 raw-net pairs, then 1,000 Showdown pairs. Cost ≈18 GPU-hours plus evaluation.
- failure modes / confounds: Outcome Brier may improve without improving leaf ordering; attention may overfit self-play value distributions; PPO can erase a useful supervised initialization. Short-game strata must be defined by final game length only for diagnosis, never as an input.

## B3: Inject explicit mid-network matchup tokens for tactical calculation
- lever: network/architecture
- generations: both; gen9 gate first
- mechanism: After encoder layer 2, construct 24 tokens indexed by six own Pokémon × four posterior opponent-active moves. Each token contains existing `damage.py` expectations in both directions, P(KO), accuracy, speed margin, effectiveness, HP fractions, move probability, and the relevant species/move embeddings. Add one cross-attention block letting active and reserve tokens read these matchup tokens before layers 3–4. Keep the current pairwise attention bias. This changes a weak additive damage bias into nonlinear, explicitly addressable tactical representations: “this reserve revenge-KOs”, “this coverage move fails to KO”, or “our active is outsped and KO’d”. It directly targets calculation errors without distilling search.
- evidence for: The short-game deficit persists through `cd@2030`: 53.4% versus 64.6% in long games (`dg-08`), and gen4 raw is 51.5% versus 62.8% (`v2g4-16`). Lookahead2 does not repair it (`la2-len1`). Jaxcalibur’s public architecture similarly uses 24 mid-network matchup tokens; our 5.8M parameters therefore do not preclude a representation, rather than capacity, bottleneck.
- evidence against / prior attempts: This is not F4 damage-table fidelity: it uses the existing table unchanged. It does not revive killed P5 speed/item filtering (`dg-09`), parked pre-Tera visibility (`g9q-33`), or ExIt-LA2 (`ns-27/28`, `ns-33/34`). It also explains why merely adding leaves (`ns-25`) need not teach the raw net tactics.
- predicted effect: +0.3–2.0 points overall vs Foul Play @200k, with +2–6 points in short games; near-zero long-game effect is plausible.
- cost: 4 engineering days; ≈0.2M added parameters and an estimated 10–20% throughput penalty. Offline probe ≈6 T4-hours; 30M fork ≈6 A40-hours; full 150M fork ≈28 hours.
- kill test: **Stage 0:** on 100,000 logged transitions, with 20,000 held-out by battle, train matched frozen-trunk readouts with/without deterministic matchup tokens to predict exact next-exchange HP and faint outcomes. Require ≥5% faint-Brier and ≥3% HP-MAE reductions, CIs excluding zero; otherwise KILL. **Stage 1:** 30M fork versus matched continuing control, both cooled, 4,000 duplicate pairs. GO at overall Δ≥+2 h2h with CI above zero and short-game Δ≥+4; KILL at overall Δ<+1 or short Δ<+2.
- scale-up if GO: Extend to 150M steps, run 1,000 fixed-200k FP pairs, then replicate the identical mechanism in gen4 at 60M steps.
- failure modes / confounds: Existing pair features may already encode sufficient tactics; posterior move aggregation can hide decisive low-probability coverage; probe gains may not improve policy. Extra sequence length can reduce RL throughput, so comparisons must be matched by transitions, not wall time.

## B4: Add public-history tokens before attempting recurrent belief read-back
- lever: inputs/belief
- generations: both
- mechanism: Append eight public event tokens to the present 21-token observation: acting side/species, move or switch, target, damage-fraction bin, faint, and item/ability/Tera reveals. Never encode unrevealed private attributes. This supplies order-dependent evidence—damage rolls, repeated moves, switches after reveals, and tactical sequences—that the current memoryless encoder cannot reconstruct. Use per-side encoder routing so every frozen/snapshot opponent retains its original observation. Only if history tokens pass should a second arm feed detached previous-turn item/ability/move posterior embeddings into a recurrent belief token; bundling both initially would confound representation with belief recurrence.
- evidence for: Our net has neither history nor aux-prediction feedback, despite opponent sets being revealed sequentially. Jaxcalibur uses 16 history tokens and recurrent item/ability beliefs. I infer this limits both next-action anticipation and tactical leaf evaluation, particularly against search opponents that punish repeated, context-dependent mistakes (`dg-08`, `v2g4-16`).
- evidence against / prior attempts: `g9q-33` tested only own pre-Tera types; killed `dg-09` tested a speed-order/item-posterior filter. Neither measures temporal evidence. F2 Tera supervision and removed-item fidelity remain orthogonal, and are not bundled here.
- predicted effect: +0.5–2.5 raw-net points vs Foul Play @200k; recurrent read-back is an additional, unpriced experiment rather than assumed upside.
- cost: 3–5 engineering days including encoder routing; ≈4 T4-hours offline, 6 A40-hours for 30M, and 28 hours for 150M. Expected throughput loss 10–20%; fork only, so no direct G9q risk.
- kill test: **Stage 0:** using 300,000 train/60,000 held-out states from disjoint battles, compare observation-only and history probes for opponent-next-action loss and final-return residual Brier. GO only if next-action cross-entropy falls ≥1.5% and residual Brier ≥1%, both game-bootstrapped CIs excluding zero; KILL if both improvements are <0.5%. **Stage 1:** 30M routed fork, 4,000 duplicate pairs; require Δ≥+2 h2h with CI above zero and no significant short-game regression.
- scale-up if GO: Extend to 150M, confirm over 1,000 Showdown pairs, then run the separate recurrent-belief arm at 30M before any gen4 replication.
- failure modes / confounds: Probes may exploit battle-ID memorization unless splits are by game; frozen-opponent routing bugs can invalidate training; histories can overfit self-play habits; detached recurrence may still accumulate posterior errors.

## B5: Move PPO toward its measured gradient-noise scale
- lever: training/optimization
- generations: gen9, then gen4 only if replicated
- mechanism: `dg-06` implies batches roughly 50–170× below the noise scale, while clipping is active in every minibatch. Test `batch_size=16,384` through four-microbatch accumulation, retaining the 40,960-transition rollout and three epochs. Run unchanged-lr first; only if gradient alignment improves but learning per transition stalls, test the cleanly factored lr=1.4e-4 arm. This is not generic longer training: it tests whether `g9q-34` futility results from noisy, clipped updates rather than exhausted representation capacity.
- evidence for: `G9q-cd@2700` versus `cd@2030` was 49.8% (`g9q-34`), whereas earlier increments remained positive (`g9q-29`, `g9q-31`). Measured coherence ≈0.005 and clipping coefficient ≈0.4 (`dg-06`) supply a concrete optimization diagnosis.
- evidence against / prior attempts: Prior lr annealing (`g9q-04/05`), bf16 (`g9q-20`), entropy scheduling (`g9q-22`), and seed checks (`g9q-18/19`) did not alter gradient-noise scale.
- predicted effect: 0–2.0 points vs Foul Play @200k; genuinely zero remains plausible, hence the cheap pre-gate.
- cost: 2 engineering days; Stage 0 ≈6 A40-hours; each 60M arm ≈11 A40-hours plus 2 Dojo evaluation hours.
- kill test: Compute 256 same-checkpoint microbatch gradients and virtually aggregate them into 4,096/16,384/65,536 batches. Proceed only if 16,384 reduces relative gradient-noise norm ≥1.7× and raises median clipping coefficient ≥0.7; otherwise KILL. For each 60M arm, require cooled Δ≥+1.5 h2h over 4,000 pairs with CI above zero; do not run the lr arm if unchanged-lr already passes.
- scale-up if GO: Run 200M steps, then test rollout=262,144 with batch=65,536 as a separate arm. Confirm over 1,000 FP pairs before adopting.
- failure modes / confounds: Larger batches reduce optimizer updates per transition; √batch lr scaling can destabilize PPO; same-checkpoint coherence may not predict training dynamics; virtual aggregation cannot expose within-epoch staleness.

MEMBER B TOP PICK: B1 — It fixes a concrete information-set error that can simultaneously explain our negligible search gains, flat deepening, and tactical losses to search opponents.

---
## Compact Reference (Hard Rules, Baselines, Closed Rows & Hardware)
- **Standings vs Foul Play @200k:** gen9 LA2(cd@2030) 61.60 [58.80, 64.40] (`ns-32`), raw cd@2030 60.8 [57.9, 63.7] (`g9q-32`); gen4 incumbent 59.50 (`fp4-12`) / 58.25 (`ns-36`), raw R1b-F-cd@640M 59.85 (`v2g4-16`), LA2-gen4 58.58 (`ns-37`, Δ+0.33 KEEP `ns-38`).
- **2026-11-27 PLATEAU (`g9q-34`):** cd@2700 vs cd@2030 = 49.8% ± 1.8% (1,200 pairs, FUTILITY both ways). Prior steps gained +2.0..2.5 (`g9q-21`, `g9q-29`, `g9q-31`).
- **Short-game gap (<25t vs ≥25t):** gen9 cd@2030 53.4% vs 64.6% (`dg-08`), gen4 raw 51.5% vs 62.8% (`v2g4-16`), gen4 search 57.1% vs 60.3% (`fp4-12`); LA2 short-game Δ −3.0±7.7 (`la2-len1`).
- **Model & Recipe:** v2 = 4L, d=256, 8H, ffn_mult=1, 5.8M params, 21 tokens (no history, no recurrent belief), value head = `cat([field_t, mons_t.mean(1)])` (`model.py:437-440`). PPO: rollout 40,960, 3 epochs, batch 4096 (micro 2048), lr 7e-5 const, clip 0.1, ent 0.01, zero_avoid 0.003, vf 0.5 BCE, aux 0.1, max_grad_norm 0.5, GAE λ 0.754, opp mix 49% self / 36% frozen (BC-P3 + frozen-best) / 10% snaps / 5% baseline. `dg-06`: value/policy trunk grad = 3–4%, clipping active 100% (coef ~0.4), policy-grad coherence ~0.005 (noise scale ~2–7e5).
- **Closed / Failed:** deepen 4x FLAT (`ns-25` 51.72), V3 GPU-MCTS failed throughput (`ns-12`), NNUE failed (`ns-16/17`), ExIt-LA2 hard (`ns-27/28`) & soft (`ns-33/34`) NO-GO, P1 own pre-Tera 30M PARK (`g9q-33` 50.65), P5 speed+unlocked filter KILL (`dg-09`), G9r lr-anneal (`g9q-04/05`), G9t λ=0.5 (`g9q-09/10`), G9qent (`g9q-22`), bf16 (`g9q-20`), EMA (`v2g9-18`), actor-stream overlap (`v2g9-21`), BC-P4 2x wide (`bn-01` BC-only), G9E 100M exploiter 50.47 (`ns-30`).
- **Competitors:** Jaxcalibur (8.5M net ~2400 Elo + 16 history + 24 mid-net matchup + recurrent belief + depth-4/20,480-rollout/32-world IS-pUCT +100-150 Elo → 2557 peak); MissingNo.Zero (3M PPO net, no human data, gen9 66.7% raw, gen4 61.6% raw / 67.5% search).
- **Hardware & Power:** A30=G9q (don't disrupt before GO), A40=G9-P4 keep-alive (FREE for forks after offline gate; ~1.56k sps ≈ 5.6M steps/h), T4=gen4 (388 sps), Data host A16 (in-process h2h 4,000 pairs ≈ ±1.1 h2h in ~30 min), Slot 24 CPU+T4 (1,000 raw FP games ~2h, 1,000 LA2 FP games ~6h; ±3 pts), VM (T4, ~88 GPU-h). h2h→FP transfer ≈ 0.5×.
- **Hard Rules:** General strength only (no FP rule modeling/GPL code); no Jaxcalibur training data; per-side encoder routing for obs changes; pre-register 1 change at a time; never release GPU allocations.


---
## Appendix: Verified `docs/thesis/data/results.csv` Rows (32 cited ids)
| id | date | question | arm A | arm B | harness | games | estimate [95% CI] | verdict | outcome |
|---|---|---|---|---|---|---|---|---|---|
| bn-01 | 2026-11-18 | BIGNET E1A (decision of record): BC of a 2x-wide net (D384L4, 11,606,329 params) vs BC-P4 (5,809,977) on the same P4 data / recipe / steps | BC D384L4 @140,880 steps T 0.5 | BC-P4 T 0.5 | in-process fastenv simulator (spd_h2h on the GPU Dojo VM, T4), du | 8000 | 50.13 [49.09, 51.17] | NO DIFFERENCE SHOWN => bigger-net arm stops at this size (control S not run) | null |
| dg-06 | 2026-11-20 | VTG probe: trunk-gradient norm of the value loss vs the policy loss under G9q's recipe (MissingNo.Zero reported value ≈ 50× policy) | G9q-cd@1350 / G9q@1540M | - | fixed weights, fresh fastenv self-play rollouts (100 / 240 miniba |  | 3.8 [3.5, 4.3] | no value swamping (value gradient ≈ 3–4% of the policy's) => no value_trunk_grad arm; clipping active in 100% of minibatches (coef ≈ 0.4) | info |
| dg-08 | 2026-11-23 | Win rate vs Foul Play by game length, raw cd@2030 (F2030 games, fixed 200k) | raw cd@2030 < 25 turns: 53.4% [48.1, 58.6] (341 g) | >= 25 turns: 64.6% [60.9, 68.2] (659 g) | F2030 games | 1000 | 53.4 [48.1, 58.6] | short-game gap narrowing across nets (cd@805 48.4, cd@1350 51.3, cd@2030 53.4; different seeds/budgets) but persists vs long games | info |
| dg-09 | 2026-11-28 | P5 Step 0: speed-order and unlocked filter vs the v2.1 item posterior, and next-race log-loss under DamageFeatures.speed | filtered posterior (observed speed races + unlocked) | v2.1 consistent_revealed | cd@805 self-play logs (job 1173949); DamageFeatures from src-24c6 | 3000 | 1.485 [, ] | KILL: TV rate < 2% and log-loss lower endpoint <= 0; do not port the filter | info |
| fp4-12 | 2026-11-24 | Council P3 arm (i): the incumbent gen4 bot (search + fitted eval + v1@500M prior, fp4-04 config) vs Foul Play gen4 at a FIXED 200k iteration | gen4 search bot (fp4-04 config, 4 x 1 s, K 4) | Foul Play gen4 (8f541f8) at 200k it. | wsp gen4 fixed-iteration launcher (fp4_iters, ITERS_OK) + gloria  | 1000 | 59.50 [56.69, 62.31] | measurement: the gen4 headline at the fixed yardstick (time-based fp4-04 was 59.19); short (<25 turns) 57.1%, long 60.3% (per game) | info |
| fpr-302877 | 2026-10-28 | 8 determinizations instead of 4 (2x compute) | SearchPlayer 4x1 s, v1 prior (net not logged), samples= | Foul Play gen4 | gloria slurm_foulplay.sbatch | 400 | 53.6 [49.3, 57.9] | no gain | null |
| g9q-04 | 2026-11-12 | G9r (power-law lr decay) 25M harm guard vs G9q | G9r @25M | G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 1800 | 49.86 [47.68, 52.17] | no harm => continue | null |
| g9q-05 | 2026-11-12 | G9r-cd vs G9q-cd @50M (rule 2, decision of record) | G9r-cd @50M | G9q-cd @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 3200 | 48.12 [45.04, 51.37] | UNDECIDED (both FUTILITY) => no gain; G9r parked | null |
| g9q-09 | 2026-11-14 | G9t (GAE lambda 0.5) 25M vs G9q | G9t @25M | G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 2400 | 49.9 [48.0, 51.8] | CONTINUE (both FUTILITY) | null |
| g9q-10 | 2026-11-14 | G9t-cd vs G9q-cd @50M (rule 2) | G9t-cd @50M | G9q-cd @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 4000 | 48.1 [46.7, 49.5] | STOP: G9q-cd > G9t-cd SUCCESS (MUE 51.71 [50.25, 53.16]); G9t parked | negative |
| g9q-18 | 2026-11-15 | seed variance: G9q2 (same recipe, new seed) vs G9q @25M | G9q2 @25M | G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 2800 | 50.2 [48.5, 51.9] | both FUTILITY | null |
| g9q-20 | 2026-11-16 | bf16 autocast speed (A40, G9q recipe) | bf16 | fp32 | trainer sps microbench (24 updates each) |  | 101.8 [, ] | SKIP (needs >= 1.15x): stay fp32 | null |
| g9q-21 | 2026-11-15 | G9q still improving: cd@805 vs cd@605 | G9q-cd @805.03M | G9q-cd @605.04M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 2800 | 52.46 [50.67, 54.22] | IMPROVING | positive |
| g9q-22 | 2026-11-16 | entropy schedule 0.01 -> 0.001 (G9qent), cooled vs cooled | G9qent-cd @880M | G9q-cd @885M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 3000 | 50.64 [48.92, 52.48] | NO GAIN (both FUTILITY) | null |
| g9q-29 | 2026-11-19 | G9q still improving: cd@1350 vs cd@805 (R1350) | G9q-cd @1355.04M | G9q-cd @805.03M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 3400 | 52.05 [50.45, 53.62] | IMPROVING: SUCCESS at look 17 (naive 52.44%, 95% repeated CI [50.43, 54.45]); reverse test FUTILITY at look 4; new deployment-net candidate, F1350 released | positive |
| g9q-31 | 2026-11-23 | G9q still improving: cd@2030 vs cd@1350 (R2030) | G9q-cd @2035.04M | G9q-cd @1355.04M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 3600 | 51.99 [50.40, 53.56] | IMPROVING: SUCCESS at look 18 (naive 52.22%, 95% repeated CI [50.25, 54.19]); reverse FUTILITY at look 6 | positive |
| g9q-32 | 2026-11-23 | raw G9q-cd@2030M vs Foul Play gen9 at FIXED 200k iterations/state (F2030, seed 8203222) | G9q-cd@2035.04M T 0.5 | Foul Play gen9 (8f541f8) at 200k it. | fp9 harness with wsp fixed-iteration launcher (fp9_iters 82a207a6 | 1000 | 60.8 [57.9, 63.7] | CONFIRMED (lower 95% > 50%); first headline at the fixed 200k yardstick; cd@1350 59.1 time-based (not paired) | positive |
| g9q-33 | 2026-11-25 | Council P1 (decides): own pre-Tera visibility (spec v2.2a: our own Tera types from the request) — fork E (v2.2a learner) vs fork C (v2.1), e | E-cd (v2.2a) @2245.08M | C-cd (v2.1) @2245.07M | in-process fastenv simulator (spd_h2h_tera, per-side encoder rout | 8000 | 50.65 [49.65, 51.65] | PARK (GO needed lower 95% > 50.5; REPLICATE (50.0, 50.5]): a small positive point estimate after a 30M fork, not shown; may need a longer fork. Verdict chain attempt 1 was an infrastructure void (miss | null |
| g9q-34 | 2026-11-27 | G9q-cd@2700 vs deployment net cd@2030 (R2700) | G9q-cd@2705.06M T 0.5 | G9q-cd@2035.04M T 0.5 | in-process fastenv (netv2_cmp_step), duplicate pairs, group-seque | 600 | 47.09 [43.47, 50.91] | NOT SHOWN: FUTILITY at look 3 (a gain of >= 2 points unlikely). Reverse also FUTILITY, MUE 50.41 [48.57, 52.37] over 1200 pairs. All pairs 49.8% +/- 1.8% (1200 pairs). cd@2030 stays; F2700 1561232 wit | null |
| la2-len1 | 2026-11-19 | LA2-FP post hoc (informational, not pre-registered): lookahead2 - raw paired gain by team-pair mean game length | lookahead2 cd@805 - raw cd@805 vs Foul Play (points) |  | LA2-FP games (fastenv Stage 3 harness), pairs classed by the mean | 2000 | -5.9 [-15.0, 3.2] | short pairs (<25 turns, 133) -3.0 +- 7.7; long (367) +2.9 +- 4.7: lookahead2 does not fix the short-game weakness | info |
| ns-16 | 2026-11-16 | NNUE gate 1: 155k CPU student vs teacher and evaluate() (set H, human, K 4 dets) | student AUC 0.714 | evaluate() AUC 0.718 / teacher 0.748 | offline, 3,000 positions |  |  [, ] | FAIL (Bet 2 as designed stops) | negative |
| ns-20 | 2026-11-17 | LA2-FP Q2: paired gain of lookahead2 over the raw net vs Foul Play | lookahead2 - raw (points) |  | paired per team pair | 2000 | 1.3 [-2.71, 5.31] | NOT SHOWN | null |
| ns-21 | 2026-11-17 | scale gate T2: lookahead2 vs deepen D1 (1,024 extra leaves) | lookahead2 (cd@805) | deepen D1 | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 600 | 49.13 [45.41, 53.21] | FUTILITY: 1x not shown worse than lookahead2 (naive 48.50 [45.03, 51.97]) | null |
| ns-25 | 2026-11-19 | scale gate T1 (decides): deepen D4 (4,096 extra leaves) vs D1 (1,024) | deepen D4 on cd@805 | deepen D1 on cd@805 | fastenv Stage 3 slot harness (Showdown, 10 workers/side, one T4) | 1200 | 51.72 [49.16, 54.40] | FUTILITY at look 6 => combined FLAT: stop this route (4x does not buy >= 3-4 pts) | null |
| ns-27 | 2026-11-19 | ExIt-LA2 stage 1 T1 (decides): cd@805 fine-tuned toward lookahead2 played policy (E) vs toward its own policy (C), 120k self-play positions | E (ExIt fine-tune of cd@805) | C (own-policy fine-tune) | in-process fastenv simulator (spd_h2h), duplicate pairs, T 0.5 | 15848 | 48.17 [47.47, 48.87] | HARMFUL (upper 95% < 50): distilling lookahead2 policy into the raw net weakens it ~1.8 pts; manipulation r_E 0.347; value unchanged | negative |
| ns-28 | 2026-11-19 | ExIt-LA2 stage 1 T2 (decides): E vs the unmodified cd@805 (S) | E (ExIt fine-tune of cd@805) | S = G9q-cd@805.03M | in-process fastenv simulator (spd_h2h), duplicate pairs, T 0.5 | 15834 | 48.14 [47.45, 48.83] | HARMFUL | negative |
| ns-30 | 2026-11-24 | G9E exploiter E1 (decides): G9E-cd@100M (trained only vs frozen cd@1350, from its weights) vs cd@1350 | G9E-cd @1460.08M | G9q-cd@1355.04M | in-process fastenv simulator (spd_h2h), duplicate pairs, both T 0 | 4000 | 50.47 [49.05, 51.90] | ROBUST (upper 95% < 55): a dedicated 100M-step RL exploiter cannot exploit cd@1350; vs uncooled G9q@2155M 50.53, vs cd@805 50.45, at T 1.0 51.33 (info) | null |
| ns-32 | 2026-11-24 | Benchmark bot headline: lookahead2 on cd@2030 vs Foul Play gen9 at FIXED 200k iterations/state (LA2-FP200) | lookahead2 cd@2035.04M δ 0.0025 | Foul Play gen9 (8f541f8) at 200k it. | fastenv slot harness + wsp fixed-iteration launcher (8 FP instanc | 1000 | 61.60 [58.80, 64.40] | measurement (headline): raw cd@2030 60.8 [57.9, 63.7] on other teams (not paired) | info |
| ns-33 | 2026-11-24 | Council P2 T1 (decides): ExIt with a soft completed-Q target: cd@805 fine-tuned on ns-27's 120k positions toward pi_imp ∝ p·exp(β(Q̂ − V)),  | E′ (soft-target fine-tune of cd@805) | C (own-policy fine-tune, ns-27) | in-process fastenv simulator (exit_la2.py eval), duplicate pairs, | 7844 | 50.20 [49.25, 51.16] | NO-GO (GO needed lower 95% > 50.5 vs C and > 50.0 vs S): the soft target removes ExIt-LA2's harm (ns-27 48.17) but adds no strength; closes the ExIt-LA2 line in both forms | null |
| ns-34 | 2026-11-24 | Council P2 T2: E′ (soft-target ExIt fine-tune) vs the unmodified parent cd@805 (S) | E′ (soft-target fine-tune of cd@805) | S (G9q-cd@805.03M) | in-process fastenv simulator (exit_la2.py eval), duplicate pairs, | 7850 | 50.09 [49.11, 51.07] | NO-GO (with ns-33): no gain over the parent; held-out KL(pi_imp ‖ E′) 0.043, value unchanged | null |
| v2g4-16 | 2026-11-24 | Council P3 arm (ii): raw R1b-F-cd@640.04M (5M cooldown of R1b-F@635.04M) at T 0.5 vs Foul Play gen4 at a FIXED 200k iterations/state (same t | raw R1b-F-cd@640.04M T 0.5 | Foul Play gen4 (8f541f8) at 200k it. | wsp gen4 fixed-iteration launcher (fp4_iters, ITERS_OK) + netv2 v | 1000 | 59.85 [56.90, 62.80] | measurement: the raw v2 gen4 net matches the gen4 search bot; short (<25 turns) 51.5% [45.5, 57.6] vs long 62.8% [59.3, 66.3] (per game) | info |
| v2g9-18 | 2026-11-09 | EMA weights vs raw weights (G9p @65.97M) | G9p EMA | G9p raw | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicat | 2000 | 51.4 [49.4, 53.4] | no clear gain | null |

