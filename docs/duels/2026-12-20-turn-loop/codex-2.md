# Round two · Sharing can help without a loop

[A] Keep the frozen parallel head for the live budget. Adopt the builder’s all-action replay experiment first. Reverse my choice on higher held-out match gain at equal collection cost and search latency.

[M] Measurements below use codex-check-2.py on the reader d.npz with ceiling.py weights. Measurement errors use a delete-one-seed jackknife. Model details come from src/porygon/v2/model.py. Builder section numbers refer to builder-check.py.

## What the theorems establish

[T] **T1 holds.** Given our observation o and forced action, repeated deterministic computation remains a function of those inputs by composition. The trunk could encode damage indirectly.

[T] **T2 holds generically and is stronger.** Let d be state width, K the number of horizons, q outputs per horizon, A the shared linear map and C its readout. For horizon k let Θₖ be its desired q×d map. Stack all except the last into X and all except the first into Y. For K≥2, generic realization Θₖ=CAᵏ is possible exactly when q(K−1)≤d. Then both stacks generically have independent rows. Extend each to a basis, map the first basis to the second by right multiplication with invertible A, and set C=Θ₁A⁻¹. Otherwise XA=Y forces rank[X Y]≤d. Here is why generic targets violate this rank test.

[T] Make the first d rows of X the identity matrix and all remaining rows zero. Give the last row of Θ_K a nonzero entry. Then X has rank d but a zero row with nonzero successor violates XA=Y. That nonzero minor is polynomial, hence generically nonzero. For specific targets, exact feasibility requires and suffices that some A solves XA=Y with every first-head row in its row space. Solve CA=Θ₁ row by row and iterate.

[D] At d=256, the limits become floor(256/2)=128 for K=3 and floor(256/7)=36 for K=8. Both can attain a generic least-squares fit. Arbitrary fitted maps need not. A zero first head forces every later head to vanish.

[T] **“Saves no label” fails as inference.** Successive rows of norms .01 and 1 require operator norm ≥100 by submultiplicativity, even with independent directions. Under squared parameter penalties A alone then costs ≥10,000 versus 1.0001 for two direct rows. At A=C=0 both gradients vanish by the product rule while direct regression can move immediately. Conditioning on a fixed context preserves the construction only for unrestricted maps per context. One common A must satisfy all stacked equations. Even unit rows can be ill-conditioned. Two rows .01 apart with successors one unit apart again force norm ≥100 by subtraction.

[T] The actual pre-normalized residual Block adds a bounded vector for fixed finite weights because RMS normalization bounds each token and attention averages values. On inputs scaled without bound, dividing by scale leaves the same leading linear readout every step. Thus it cannot implement arbitrary different linear heads globally. This example leaves approximation on normalized game tokens open.

[T] **T3 fails as a prohibition.** The first action is forced and the second sampled, so their state kernels can differ. Carry the full history and action. From each such pair simulate the joint turn and sample the next parent action. This identical kernel operates immediately, initialized with the candidate.

[T] **T4 holds as a sufficient bound.** Coupling each matched step with mismatch probability bounded by the uniform one-step total variation error ε gives error ≤100[1−(1−ε)ᴷ]≤100Kε points per action. At K=4, ε=.0025 suffices for one point. Cancellation or constant values make it unnecessary. No kernel error was measured, leaving the trivial 100.

[T] **T5 holds** for maximizing expected critic since expectation defines that objective. Even at later horizons a sufficient statistic can replace the full law. Equal future values across hidden states make one scalar sufficient.

[T] **T6 holds under intervention** with independent simultaneous randomization. Replacing our action leaves the reply unchanged, so reply-only terms cancel by subtraction. Observational conditioning can fail with shared randomness.

[T] **T7 fails as written.** Fix teams, actions and a pivot move. Different opponent policies can select different replacements before the turn ends. Fully specified simulator steps are invariant.

[T] **T8 needs correction.** Let e denote persistent opponent type and j its reply. Real games weight conditional action means by P(e|o), whereas the table uses ½ each. If a revealed move makes S 90% probable and type means are 100 and 0, replay averages 90 versus 50 under equal conditional weights. Equality holds for the on-policy posterior target by iterated expectation. Selecting the best coefficient on validation also biases its reported score upward since expectation of a maximum dominates maximum expectation.

[T] **T9 holds for conditional means.** Subtract the conditional mean given o,j. Its residual has zero conditional expectation, eliminating the variance cross term. Estimating reply probabilities can surrender the saving. For deterministic payoffs 100j with binary j, plugging in empirical frequencies exactly reproduces the ordinary sample mean.

## When sharing wins

[T] At fixed inference limit and collection budget B, each feasible method gets floor(B/c) examples at cost c each. Under squared error, a loop wins exactly when its reduction in integrated prediction variance exceeds its increase in integrated squared bias against every feasible rival. Expand around the mean trained predictor to cancel the cross term. Both terms include optimization and label design. For match utility the exact test instead compares expected returns under each deployed policy, equivalently cumulative old-policy advantages under new visitation by telescoping values. Dimensions alone decide neither. At a specified risk threshold the exact label test compares the smallest sample counts reaching it, charging each trajectory for all its targets. These learning curves are unmeasured.

[M] The cache has no trunk features, trained predictions, reply identities or timings. It permits a restricted sharing test. Cross-half covariance estimates true covariance under independent unbiased halves of the simulated critic differences. Turn two retains 13.15±.72 points² after best affine prediction from turn one, computed as variance minus squared covariance divided by first variance. A scalar affine recurrence loses signal. Nothing here rules out a richer hidden state.

[D] Estimate the turn-two mean by averaging turns one and two on the same paths. With k independent worlds per type, squared bias is one quarter the cross-half product averaged over positions for the horizon difference, 3.53. Within-type sample variances give noise saving 46.04/k including path covariance. Pooling wins exactly below 46.04/3.53≈13 worlds per type under this model. At four it saves 7.98±.18 points². At sixteen it loses .65±.19. Parallel heads can pool too.

## Costs, extrapolation and payoff

[D] **Cost ratios hold conditionally.** With nine actions and horizon h, builder assumes 2+9(2h−1) passes. Multiplying squared spread by (passes × (1+noise ratio))^−.345 reproduces .73/.53/.35 relative efficiency at 2/4/8 turns and .52/.80 for terminal labels. Terminal crossover exponents are .224/.304 for assumed variances 110/169. The former is cross-opponent covariance. G9s variance remains unknown. Calibration alone cannot justify the 1.6× pairing claim. A perfect early predictor followed by the constant base rate is calibrated at both times yet forgets the outcome.

[M] Randomizing one opponent adds a quarter of the squared type contrast to mean within-type noise by total variance. Turn one gives (83.36+24.04/4)/53.74=1.66 versus 1.57 for the stratified approximation.

[D] **11% fails as a bound.** With ten move slots there are 28 reply rows. Including omitted projections gives 4.19M multiply-adds. When auxiliary logits were off, seven switch and twenty move evaluations add 7×1025×256+20×897×256=6.43M. Together that is 31% of 33.93M block work, versus .132/33.93=.39% for my two candidates. The model allows 24 slots. These counts exclude latency effects. The 83k parameter scale is plausible because the opponent networks already exist.

[D] **Scaling remains unproved.** Effective exposure multiplies by (40M/2.57)/(161588/3.2)=308. A curve flattening at the last observation fits the same measurements and gives 5.4% versus 5.4%×308^.345=39%. Fact 4 measures choice gain, a different response. At eleven passes each, 40M roots fit 440M of the assumed 485M passes before training and replay overhead.

[D] **Capture fails as a ceiling.** Using Z, the standardized sampled critic difference, average max(0,m+rsZ) for mean m, spread s and correlation r. From turn one to eight rare gain rises .343→.845, about 146%, and zero-margin gain 1.87→2.51, about 34%. Half the first rare gain still requires r²≈.588 under shape preservation, implying (.588/.054)^(1/.345)≈1,015 times the data under the disputed curve. At r²=.143 the proxy retains 5.9% versus the withdrawn 2.4%. No evidence establishes orthogonal incremental signals or geometric retention.

[D] In section 9 with turn-one Z, margin −m/s=.47 predicts 3.82% capture. Matching 3.2% requires .568 and predicts 1.06% at smaller scale versus 1.3% observed. This does not identify close margins. Measured one-turn search gains also cannot bound a different policy. Its changed visitation can help or hurt.

## Revised forecast and kill test

[A] Retain codex-1 Q6 priors except replace .8 with measured turn-two mean |Z|=.647. Test shape transfer on close pairs. For comparison rerun builder section 9b with empirical margin fitting and common assumed true variance 13². These budgets differ. My head wins on added inference work and preserves the parent, while the table has higher modeled raw gain.

[D] Multiplying opportunities, transferred mass, absolute standardized score and projected spread gives parent median 2.473×.175×.647×1.704=.48. Intervals are central 80%. FP means Foul Play. Share is affine explained percent on rare G9s differences. Gains are points per game.

|[D] design and outcome|median [interval]|P>0|P≥2|
|---|---:|---:|---:|
|Parallel share|1.75 [.08,6.87]|1|.46|
|Parallel parent|.48 [−.47,1.42]|.74|.020|
|Parallel FP|.24 [−.61,1.09]|.64|.004|
|Parallel search FP|0 [−.82,.82]|.50|.001|
|Table share|5.43 [1.20,11.74]|1|.82|
|Table parent|1.16 [−.11,3.12]|.88|.27|
|Table FP|.71 [−.35,2.20]|.79|.13|
|Table search FP|.16 [−.53,.91]|.61|.003|

[D] **Power holds conditionally only.** Section 10's Gaussian approximation with known noise gives .978 pass probability at exponent .2. The .94 comparison assumes a standard error of .64 percentage points for the difference. Two .45 errors can differ with error .90 under negative correlation, giving Φ(1/.90)=.87 where Φ is the standard normal distribution function. A single scale cannot distinguish exponent from intercept. Testing two loop arms also needs a joint error rule. Opponent holdout must use independent S/P4 worlds to score their mixture and G9s outcomes for transfer.

[T] The .45 ceiling fails at fixed noise ratio. Independently zero both centered Gaussian score and label on 90% of games. Correlations and variance ratios survive common thinning. Only about 8,000 games carry second moments, multiplying the section 10 error .356 by √10 to 1.13 percentage points. This is a counterexample to the approximation as a bound.

[D] **Match power fails.** Independent fair binary game scores have paired difference standard deviation 50√2 points. A two-sided 5% test needs approximately (2.8×50√2/1.5)²=17,423 pairs for 80% power. At 4,356 power is .29. The smaller design needs paired deviation about 35.4, still unmeasured.
