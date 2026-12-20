# Round three · Repair continuation values first

## Drift and its cause

[T] **T10 holds for full history.** Let V be the frozen critic in win points, K the horizon in turns and cₖ the expected V after k turns given our root history and forced action. Let g be the conditional mean next change in V under parent play against the chosen opponent, zero after termination. Telescope V from turn one to K and condition each change on its history. Taking root expectations gives c_K = c₁ plus expected g summed over turns 1 through K−1.

[T] **The compressed version is unproved.** Suppose two equally probable histories reveal opposite hidden bits, then merge into one token state. If the next change is +10 or −10 according to the bit, pooled g is zero and each root prediction misses by ten. The same time-augmented action-conditioned kernel works when the state preserves the joint posterior over hidden teams, opponent type and private histories. Sample replies from that posterior and update it using replies and observed outcomes, including pivot choices. Resampling type independently turns two perfectly correlated binary replies into mismatches half the time. Branches preserve only dependencies their state retains.

[M] **Drift replicates.** In codex-check-3.py I used 16,380 complete d.npz rows, ceiling.py weights and all 56 ordered unequal world-index pairs. For each world subtract the turn-one rare-minus-parent critic gap from the later gap. Average cross-root covariances of those changes across distinct indices, assuming independent worlds. S denotes self-play and P4 the human-trained opponent. Errors are delete-one-seed standard errors in points².

|[M] Turn|S variance|P4 variance|Cross covariance|Equal mixture variance|
|---|---:|---:|---:|---:|
|2|19.2±1.3|13.0±.8|11.5±.8|13.8±.8|
|4|29.5±2.0|22.5±1.2|18.0±1.0|22.0±1.0|
|8|36.2±2.6|30.5±1.8|23.3±1.3|28.3±1.1|

[D] At four turns the opponent contrast has variance 29.5+22.5−2×18.0≈16.0. Mixture drift covaries −7.99±.95 with the first estimate. Cross covariance alone cannot identify a common component or justify orthogonal gain accounting.

[T] For terminal paired result T, first prediction b and added drift d, squared error saved is 2d(T−b)−d² by expansion. Use distinct worlds for prediction products and require independent outcome noise.

[M] At four turns S drift saves 29.0±3.8 against S versus 13.0±4.8 using P4 drift on the same base. Against P4 its own drift saves 17.4±4.1 versus 2.4±3.2 with S drift. Mixture drift saves 17.7±3.1 against G9s.

[D] This defeats a purely P4 explanation given accurate S simulation matching critic training. The cache cannot verify that match, separate posterior error from critic error or establish calibration on actual forced histories. Even perfect consistency for parent continuation leaves room for improved future choices.

## The proposed estimator

[T] **T11 holds** for exact conditional laws, unbiased branch averages and correctly handled termination by T10 and linearity. Independent branches divide variance by their count. Systematic sampling need not. If half the paths survive with drift ten, absorbing simulation already averages five. Multiplying again by half predicts 2.5. Either sample absorption or weight conditional survivors. Assigning omitted moves average drift also breaks universal unbiasedness.

[T] **Greedy optimality fails.** Suppose parent mixes terminal actions worth zero and 100 equally. Exact parent drift from a value of 50 is zero. Choosing the better action in simulation while retaining that drift still predicts 50. Optimal backups require maximizing remaining-horizon action values and changing the drift accordingly.

[T] **T12 bounds conditional mean error only.** Insert the real-state prediction, then apply triangle inequality and conditional averaging. For eight independent branches with exact components and equiprobable drift ±10, its right side vanishes while sampling root mean square error is 10/√8=3.54. Add conditional variance of the entire paired branch sum divided by eight in mean square. Correlated branches require covariance terms.

[D] Eight balanced independent sampled trajectories have four-turn paired drift noise √(377.7/8)=6.87 points before conditional averaging. Learned g could have different variance. The claimed 1.4-point threshold ignores branch noise and possible correlation of ignored drift with first-head error.

## What T13 really buys

[T] **T13 holds** for a fixed regression operator linear in responses, including fixed ridge. Applying the same smoother to next-state features times any coefficient vector equals smoothing features then multiplying. Iterate on identical transitions with compatible features and policy. With exact conditional regression, nonlinear features also suffice by repeated conditioning. V plus one expected next change at turn one targets only turn two. Four turns require three continuation backups.

[T] **Restricted fitting can fail.** For state x in [0,1], deterministic successor x² and identity critic, a step of form a x² with fitted scalar a=1 composes exactly to x⁴. A direct fit in that class cannot match both x=½ and x=1.

[T] **No strict win over every feedforward competitor at fixed K.** Copy the trained block K times into a directed acyclic graph with identical weights and random inputs. Induction gives pathwise equality with identical lessons and arithmetic, possibly more parameter storage. This holds even with branching or maximization.

[T] Against a shallow rival there is a separation. Iterate the tent map x ↦ 2max(x,0)−4max(x−½,0) four times on [0,1]. Each iteration doubles the linear pieces because each piece spans the interval. Eight rectifiers used sequentially yield sixteen pieces. Eight in one layer have at most eight breakpoints, hence nine pieces. No such depth requirement is established here. Reachable states outside all lessons could favor a correct compositional model, but two transition laws can agree on every lesson and disagree arbitrarily there.

## Implementation and forecast

[D] **Cost holds narrowly.** Builder section B counts 4×8×3×1.995M=191.5M multiply-adds or 5.64 block-stack passes. It excludes the payoff table, initial projection and training all four codes. At the assumed 36.7 decisions per game, 44M transitions give about 1.2M forced roots.

[M] **Incomplete.** builder-check-2.py implements step and readout only. Future legal masks, updated move vectors after switches, unseen replies, opponent memory and terminal handling lack complete rules. Zero residuals initially tie the four code losses. Four deterministic codes cannot represent five distinct successors for one state and joint action. Specify tie breaking and check free-running rollouts because training selects codes using future truth.

[T] A forced action teaches dynamics. Randomize the intervention prospectively to avoid conditioning on realized game length. Its change targets the intervention, so using it as parent drift biases g whenever forced and parent action means differ. Exclude forced steps from g training. Ordinary calibration alone permits drift. A perfect forecast followed by the unconditional base rate is calibrated at both times yet forgets the outcome.

[D] **Forecast unproved.** The 19% threshold is .138×.21/.15 under assumed fidelity transfer. Paired drift noise divided by opponent covariance is 129.34/11.50=11.25 at turn two. This cannot identify real-state learnability. Shared harm draws cancel in the reported loop advantage interval. The builder’s +.01 [−.04,+.11] over its original head omits differential model damage and sampling loss. Squared correlation can equal one even with reversed signs, defeating the proposed .92 ratio gate.

## Final list

### I would sign

1. [D] My original control tests repeated depth. The builder correctly finds 34.4% power at .10 and 80% at .20 for 929 games. My frozen trunk includes damage indirectly. Its strength and close-choice frequency remain unverified.
2. [A] Deploy zero loops. If tested, put two shared applications of builder’s two-block step after the frozen trunk and before policy adjustment. Use eight branches per top-two action. Stratify by fixed opponent type, four each. Carry posterior state, actions, replies and sampled chance. Stop absorbed branches. Add mean drift at turns one and two to the direct first score. Use only at root. Reject if branch sampling eliminates held-out gain.
3. [A] Against an equally trained direct backup head I center incremental raw gain at zero. A normal sensitivity prior with scale 1.25/1.96 from BRIEF fact 4 gives 80% [−.82,+.82] points. Check by paired matches.

### I dispute

1. [D] **Unique best K.** With .95 retention and measured rare shapes, perfect initial prediction favors four, while 20% initial explained variance favors three (.053 versus .051 at two and four). Measure held-out close gain by horizon.
2. [A] **Universal critic repair.** First fit separate opponent-conditioned continuation corrections on unforced steps after interventions, keeping the deployed critic fixed. Measure forced-history residuals against the original training opponent and P4 separately with true boards and terminal anchors.
3. [A] **Loop superiority.** On identical four million transitions compare the three-turn design against two fitted continuation backups. Starting at V, twice regress successor predictions on current state under parent play, splitting by game to avoid self-fitting. Teach the direct action head that final prediction on each forced successor. Use the first top-two pair within 2:1 parent odds per fresh game. Transfer half the smaller probability toward each model’s favorite. Score paired terminal advantage against held-out G9s times signed transfer difference with parent continuation. At round-one costs and 20% disagreement the cost optimum is √(16.7×53²/(.2×13²))≈37 terminal pairs per disagreement. Score agreements zero. At assumed deviation 2.45, ceil(((1.645+.842)×2.45/.10)²)=3,713 games gives 80% power. Stop unless mean gain exceeds 1.645 sample standard errors, about .066 points per decision. This screens fixed fits, leaving smaller gains unresolved.
