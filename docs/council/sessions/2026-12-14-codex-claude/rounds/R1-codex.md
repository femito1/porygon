## 1. Diagnosis

The bottleneck is **credit for choosing one move over another in the same position**. At turn 5, the standard deviation of a single outcome is 41–43 win-rate points, against 15–17 points for true action-value differences. Yet choosing among four moves with enough terminal playouts has an estimated ceiling of 8–10 points at that one decision. There is decision signal available, and the current update extracts very little of it. Independent full-batch policy gradients have cosine similarity of 0.004–0.009. The critic’s 86.5% explained variance describes its fit to bootstrapped λ-returns across positions. It tells us little about whether the critic can separate two plausible moves from the same position.

## 2. Ideas, ranked

Gain estimates are absolute win-rate points against a fixed panel of strong checkpoints, relative to ordinary PPO continued for the same 72 A30-hours. Ranges are subjective 90% intervals. As far as I know, the battle-specific formulations in ideas 1 and 2 are unpublished.

### 1. Remove sampled one-turn noise from the policy gradient

At selected simultaneous turns, save the actual simulator state, opponent order and RNG before either move resolves. Fork the two highest-probability legal actions, chosen before sampling our action, and use the frozen public critic to compute their one-step TD residuals at the next focal request. Subtract the branch residual for the sampled action from its score-function term and add back the exact policy-weighted gradient of the branch residuals. Give unbranched actions residual zero and apply the correction outside PPO clipping, with the behavior probabilities used for importance weighting.

The correction has zero expectation conditional on the branch table, even with a weak critic. On a covered action whose branch reproduces the actual TD residual, it replaces the sampled action’s immediate contribution with an average over the policy’s choices. The continuation still carries the win signal. This differs from K4’s fitted privileged terminal critic, K1’s need for calibrated beliefs, search imitation and shared-RNG terminal pairing. The simulator’s private information is used only to construct the training correction.

**Kill test.** Collect 100,000 decisions with branching on a prespecified 20% of eligible roots. Compare actor-gradient variance at equal measured wall time across independent game blocks, charging for forks and critic calls. Kill below a 20% reduction, with an estimated budget of 1 A30-hour. **Gain +2.0 points [−1.0, +6.0].**

### 2. Predict what changes when the move changes

Fork two plausible moves from the same root, with a matched opponent order and chance seed, and follow both branches for up to three turns. Encode their future observable states with a stop-gradient target encoder anchored by probes for who can safely enter, who moves first and which KO threats survive. Train the root network to forecast the distribution of differences between those embeddings from the information available when it chooses. Feed the resulting action embeddings into the pointer head and let final wins determine how to use them.

This is supervision on the consequences of an intervention. The hard and soft expert labels taught a search preference, while the ridge ranker inherited features trained for other tasks. A branch-difference target cancels much of the shared position context and gives the network practice representing durable consequences such as opening a safe switch or losing the only answer to a sweeper.

**Kill test.** Train on 20,000 paired roots. Give the learned features and baseline features the same small ranker and terminal labels. On 1,000 fresh roots with 32 independently seeded terminal playouts per candidate, kill below +1.5 points in held-out selection value over the baseline ranker. Budget 2 A30-hours. **Gain +1.2 points [−1.4, +4.5].**

### 3. Turn battle history into likelihood updates

Maintain a small posterior over mechanically relevant hypotheses for each revealed opponent, starting from the public set generator. Update it from clean damage and move-order observations, integrating over dice, priority, speed ties and HP rounding. Feed the resulting move-first and KO probabilities into the existing damage and speed attention bias. Preserve the posterior when a Pokémon switches out.

K5 and K6 asked the network to learn inference from history, and K1 needed beliefs good enough to support whole-state search. This approach uses the simulator’s observation likelihood only for hypotheses that affect the current action. A single clean order observation can change whether staying in risks an immediate knockout.

**Kill test.** Use 10,000 held-out turns with usable mechanical evidence. Compare against a calibration head on current features, splitting by battle. Kill unless the filter reduces Brier loss by 10% on next-turn move-first and KO events where the two forecasts disagree. Budget 0.5 A30-hours plus CPU replay. **Gain +0.8 points [−0.6, +2.8].**

### 4. Make the policy represent simultaneous replies

Replace the scalar pointer score with a small table of our actions against opponent response classes, using the existing action embeddings. Fit the observed cell to the λ-return residual on ordinary self-play, pooling rare replies into an unknown class. Marginalize the table with the existing opponent-action head and use PPO to train the resulting policy. The same switch can then score well against an attack and poorly against setup, with each consequence weighted by its likelihood.

The existing opponent-action auxiliary predicts replies independently of their payoff. This architecture connects the two using actual joint choices. It needs neither a guessed opponent order at inference nor a search label. Its chance of helping is highest where two moves have similar averages but different failure modes.

**Kill test.** Fit on one million logged decisions and compare with a direct per-action return head trained on the same rows. On 800 fresh roots with 24 terminal playouts per candidate, kill below +1 point in held-out selection value. Budget 2 A30-hours. **Gain +0.5 points [−1.3, +2.6].**

## 3. JEPA

**Yes, in the paired, action-conditioned form in idea 2.** Predicting the next latent state from an ordinary trajectory mostly rewards carrying forward facts common to every move. The target I want is the **distribution of changes attributable to the choice**, over one to three turns, with an observable-state encoder anchored to tactical consequences. Judge it by independent terminal action rankings. A lower latent prediction error alone earns no further compute.

## 4. Playouts inside training

I would bet against **bulk terminal-playout labels** beating equal-compute PPO. I would take the bet on sparse one-turn branches used for gradient correction.

From turn 5, allow roughly 40–50 remaining decisions across both players. Four candidates at 12 playouts each cost 4 × 12 × 40–50 ≈ **1,920–2,400 decisions per root**. At 1,700 decisions/s, 10,000 labeled roots cost **3.1–3.9 A30-hours** before fitting. Ordinary self-play buys about **32–48 whole battles per labeled root**, using 50–60 decisions per battle. Even at 12 playouts per move, the sampling error in a two-move gap is about √(2 × 0.42² ÷ 12) ≈ **17 points**, roughly the size of the underlying gap. Shared seeds shave only 5–7% off the variance.

The dossier’s +2.7 points is the measured benefit of **using** those true-state playouts at the decision. Transfer into an observation-only policy remains unmeasured. Ordinary PPO has also stalled, so the arithmetic supports a small, compute-matched comparison, especially for branches that stop after one turn.

## 5. What would change my mind

I would drop idea 1 if the wall-time-adjusted variance reduction misses 20%. If it passes, run two equal-compute continuations per arm and evaluate each on at least 8,000 seat-balanced games against a preregistered checkpoint panel. A 90% upper bound below +1 point would make me drop it even with cleaner gradients. A gain of at least +1.5 points with a 90% interval above zero would make it my first choice for the main run.

Fork throughput and publication coverage remain unverified.