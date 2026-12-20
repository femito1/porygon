# Round 1 · Make repetition earn its cost

[A] Keep live search. If buying a student experiment, use zero loops and two parallel horizons. My operational null is that a shared block adds ≤0 expected points per close choice over this student at equal labels. Reject by Q7. This is a decision under uncertainty.

## Q1 · Estimand

[A] Model a finite simultaneous stochastic game. History H includes both sets, private observations, public events and persistent opponent type j. Our o is the model encoding of our information history. Draw H conditional on o, j equally S or P4 for training, then their action from their view without seeing ours. Apply the joint simulator with fresh luck, continue with parent against j, absorbing terminal scores 100/50/0. Check by replay, posterior calibration and opponent holdout. Live posterior or opponent mismatch changes the target.

[T] Write Qⱼ(o,a)=E[terminal score | o,do(a),j], Δⱼ=Qⱼ(a)−Qⱼ(b). Replace terminal score with parent win probability ×100 after t turns for cₜ, averaging j. For true-board paired advantage Y, any deterministic student f(o,a,b) has MSE E Var(Y|o,a,b)+E(E[Y|o,a,b]−f)² by expanding and conditioning. Repetition cannot recover the first term. A better function class, lower estimation variance or easier optimization can reduce the second. Changing opponents or labels changes the regression itself.

[M] BRIEF facts 1–7 and DEPTH-RESULT.md show flat value depth, better deep imitation from scratch (376.9 versus 384.6), search gains, train/test capture 43.5/3.2%, improving rare learning curves, opponent sign reversal and conditional knowability about 55% under calibration. RARE-LABELS.md test A even failed with cleaner targets.

[D] The capture gap is 40.3 percentage points. This supports estimation trouble, and +0.95 versus −2.42 supports target mismatch. Neither isolates recursive approximation or optimization failure. TURN-LOOP-PROPOSAL.md lacks the unlooped future-supervised control.

## Fact 8 · Audit before forecasting

[M] All audit numbers below use codex-check.py on ~/.cache/porygon/reader/d.npz with ceiling.py weights. 16,383 games, 26 seed groups, three missing final world slots. All seven spreads reproduce within 0.006.

[T] Within the selected population let half estimates Hᵢ=c+eᵢ, C=(H₁+H₂)/2 and noisy G9s result T. If errors have conditional mean zero given position and pair, zero conditional cross-covariance and zero conditional covariance with T, expansion gives Cov(H₁,H₂)=Var(c), Cov(C,T)=Cov(c,T). Thus s is the signed SD of the affine projection F(c)=m+β(c−Ec), β=Cov(C,T)/Cov(H₁,H₂). Weighted sample ratios need not be unbiased. Shared noise adds its covariance to the denominator variance, leakage into T changes the numerator. Exact c need not equal Δ.

[M] Turn two alternate odd/even split gives 6.40 versus 6.42, cross-half covariance 56.78 versus all distinct world-index cross-products 57.07 on complete rows. Cov(H₁−H₂,T)=0.21 ±1.39 seed jackknife SE. Turn twelve minus four s is 0.296 ±0.236.

[A] Assume fresh worlds independent of selection and true outcomes given inputs, ignorable missingness, representative within-stratum sampling and independent seeds. Check generator streams and rerun on fresh candidates. Split agreement cannot detect common leakage.

[M] RARE-LABELS.md says search against S selected moves. Top stratum 4,343/16,383 sampled represents 4,349/43,492. Turn two top/rest s=6.28/6.43 but raw gains +0.918/+0.066.

[D] Weighting restores roughly 10% from 26.5%, conditional on those assumptions. No correction for the initial S screen or transport to close choices. Selecting the largest estimated horizon also risks optimism since E max ≥ max E by pointwise dominance.

[T] For score X the actual gain is E[T 1{X>0}]. Calibration E[T|X]=X makes this E[X₊]. Normal X with mean m and SD s gives g=mΦ(m/s)+sφ(m/s) by integrating zφ(z)=−φ′(z). Then g′=φ(m/s), g″=m²φ(m/s)/s³. At m=0 gain is linear. For predictor P correlated r with c, its signed projected SD equals rs only if Cov(P,T−F(c))=0, by substitution. A raw c threshold can differ from F(c)>0.

[D] At r=½, t=1/2/4/12 and m=−4.375, g gives 0.080/0.128/0.177/0.205. At m=0 multiply s by 0.5/√(2π) giving 1.15/1.28/1.40/1.46. Sensitivities only.

[M] Eight worlds per type. Columns use finite C without deattenuation. Normal uses Cov(C,T)/SD(C). Next is empirical mean positive fitted projection. Last three are actual weighted T on acceptance, zero otherwise, with affine and ten-bin conditional means trained excluding each test seed.

|[M] t|normal|positive fit|raw|affine|bins|
|---|---:|---:|---:|---:|---:|
|1|.663|.305|.132|.226|.240|
|2|.753|.405|.152|.218|.282|
|4|.741|.455|−.024|.205|.215|
|12|.473|.365|−.354|.042|.042|

[T] Even for infinite worlds, E[F(c)₊] ≤ E[F(C)₊] by conditional Jensen since E[C|c]=c. Use the same deattenuated β both sides. This bounds positive linear predictions, actual gain only under calibration.

[M] Plug-in upper estimates at 1/2/4/12 are .386/.647/1.052/2.046. Upper minus ideal normal is −.354/−.301/−.081/+.816 with paired jackknife SE .044/.043/.036/.070.

[D] Strong shape failure early. The first turn contradicts the normal linear prediction by at least .354/.044≈8 estimated SE under the sampling assumptions. At twelve the bound is vacuous for challenging 1.23. Neither the infinite-world threshold payoff nor nonlinear optimal gain follows from these moments.

## Q2–3 · Labels and propagation

[T] Counterexample to strict label savings. Let a persistent scalar feature have unknown common mean θ across two steps with independent noise variance σ² on N trajectories. Separate constant heads fit two sample means. Their average equals the shared least-squares estimate exactly by differentiating pooled loss. Both have risk σ²/(2N) for θ. With within-path correlation ρ it becomes σ²(1+ρ)/(2N) by expansion, no pooling gain at ρ=1. Sharing helps versus using only the last label under independence. If means differ by d, pooling instead incurs d²/4 final-step bias squared.

[D] At N=161,588 and illustrative σ=53 (KTUNE-PREREG.md), independent risk .00869 versus .01738 points² alone. A drift exceeding 2√.00869=.186 points erases this advantage. This counterexample refutes necessity only.

[T] Marginal supervision cannot guarantee sufficiency. Two hidden binary flags distributed equally on 00/11 or 01/10 have identical marginals but equality payoff 100 or 0. Any common prediction misses by ≥50 on one. Luck, hidden teams and simultaneous replies can couple flags. A latent retaining joint histories could avoid this failure. The correct mixture transition integrates replies conditional on each hidden history, then updates the joint distribution. Averaging replies and hidden teams separately replaces their joint law by a product, exactly the dependency lost in the flags example.

[T] On full history distributions, suppose each approximate transition has uniform total variation error ε. Couple matched histories maximally by matching common probability mass, leaving ≥(1−ε)ᴷ matched after K steps. Thus paired critic error ≤200[1−(1−ε)ᴷ] points by bounded scores and triangle inequality. Different absorbing winners for two starting states give contraction coefficient one. Even zero marginal error fails to imply the required kernel guarantee by the flags example.

[D] Even ε=.01 yields 2/3.98/7.88/15.45/22.72 at K=1/2/4/8/12, vacuous for resolving even the 1.54 SD spread increase. Unmeasured ε permits the full 200.

[A] For sensitivity assume each horizon's ideal standardized signal passes through K−1 extra noisy stages after initial correlation r₁. Each maps X to .95X+√(1−.95²)Z, Z independent standardized noise. Assume zero correlation with affine residual throughout. Test on held-out paired predictions.

[D] Variance stays .95²+1−.95²=1 and covariance with that horizon's signal multiplies by .95. Divide projected SD by common r₁ and multiply fact 8 by .95^(K−1) giving 5.75/6.10/6.06/6.00/5.49/4.99/4.15. Best loop count conditional on this model is two. Retention above 6.42/6.71=.957 already lets three beat two.

[A] For direct planning transfer fact 5's local exponent p=ln(5.37/3.33)/ln4=.345 and KTUNE effective size N/(1+noise ratio). Reject on new doubling curves. No evidence this extrapolates indefinitely.

[D] Direct terminal share 10% costs 161588(10/5.37)^(1/p)=981k roots ×(16.7+8)=24.2M pair equivalents, 20% costs 7.33M ×24.7=181M. Same-opponent estimates only. KTUNE-PREREG.md attributes the sweep to a saved-feature learner, so BRIEF's last-block attribution needs checking.

[A] Budget eight paired turns per type per root. For horizon h approximate 8/h worlds by continuous allocation, ignore fixed costs and replace residual variance by signal variance for proxy labels. Falsify by actual timing and held-out correlations. With ceiling.log signal/noise Rₕ at eight worlds, noise ratio scales to h/Rₕ by independent averaging.

[D] Predict rₕ=√(.0537[3.2/(1+h/Rₕ)]ᵖ), since 1+17.6/8=3.2. Projected sₕrₕ gives 1.60/1.70/1.68/1.65/1.51/1.41/1.27. Pick horizon two, marginal lead .02, zero recurrence. These estimates offer no evidence of beating direct terminal labels at equal roots. Horizon twelve would need subsampling roots (8/12=.67 trajectories per type), so its continuous approximation is especially weak.

[A] Prefer the short-label experiment for reuse inside the simulator and direct measurement of opponent-conditioned foresight. Keep terminal regression as a cost comparator. A timed, equal-budget terminal learner winning on held-out close gains would reverse this preference.

## Q4–5 · Executable alternative

[M] src/porygon/v2/model.py forward supplies normalized 21×256 tokens and 14 pointer inputs xₐ=[candidate,field,own active,their active] of width 1024, slots 0–9 and 22–25.

[A] Freeze parent in eval mode. For each legal candidate compute uₐ=GELU(Wxₐ+b), width 64, PyTorch Linear defaults. Zₐ=Vuₐ reshaped [S,P4]×[1,2], zero V, no output bias. Only differences matter. No recurrent state. Reject this bottleneck by Q7 or negative held-out gain.

[A] For at least two legal actions and top two parent probabilities p_b≥p_a with p_b≤2p_a (ties lower index first), transfer p_a sign(meanⱼ(Zₐ−Z_b)ⱼ₂)/2 from b to a. Else unchanged. Return log probabilities with parent mask, original logits on zero transfer. Sample raw. Use same policy for our prior before existing floor and our rollout actions, leaving opponent and critic fixed. Reject by paired matches.

[D] Since |transfer|≤p_a/2≤p_b/2 and we add and subtract equally, probabilities stay valid. V=0 implies sign(0)=0. Added parameters 1025×64+64×4=65,856. Score only two candidates, 131,584 MACs versus block subtotal 4(6×21×256²+2×21²×256)=33.93M, ≤1.0039× dense MAC ratio, +67.4M per 512 calls. All fourteen cost +921,088. Excludes selection, simulator and latency.

[A] Collect 161,588 training roots per stratum plus 8,192 validation each, disjoint games and seeds. First eligible close pair per parent self-play game. Separate rare games use first root with legal p<.01, highest S-search mean among those (64 worlds, eight turns, same floor as live, lower index breaks ties) versus parent mode, fresh simulation. Test selection transfer against reader strata. Four independent posterior draws per type, shared within pair including opponent root action and common random uniforms by event, correct marginal sampling. Parent plays our side on both branches. Record both critic horizons in probability units (1+value)/2 from our side, terminal score divided by 100.

[T] Minimize mean over roots and four cells of ((Zₐ−Z_b)−mean paired difference)². Conditional expansion as Q1 proves propriety for means. Pair noise is (Var A+Var B−2Cov(A,B))/4. No independence across horizons needed.

[M] Audit turn two single-pair variances S/P4 189/217 versus independent 263/295 points².

[D] Mixture variance (189+217)/16=25.4 versus 34.9. Training 323176×32=10.34M branch turns and critic evaluations before terminal savings. Root collection and S screening excluded. Direct K=8 terminal labels on both strata would cost 323176×24.7=7.98M full-pair equivalents at KTUNE rates. Units differ, so no measured speedup.

[A] AdamW .001, decay .01, shuffled balanced batches 512, seed 0, at most five epochs, minimum validation loss including initialization, earliest tie. Freezing and game splits limit memorization. Reject if independent close gain fails to exceed zero.

## Q6 · Subjective predictive distribution

[T] For fixed opponent, sum old-policy advantages along new histories. Conditional expected reward plus next old value minus current old value telescopes to new minus old return. Thus exact gain sums signed probability transfers times old continuation contrasts under new occupancy. Old occupancy substitution fails when earlier choices change later opportunities. Search requires its own induced policy contrast.

[A] Use signed projected SD U normal with mean 1.704 above and SD 1.704/1.282=1.329 (10% wrong direction). For rare G9s assume true SD 13 from KTUNE and cap |U| at 6.42 for projection. Check against independent outcome halves. Forecast affine explained percent 100(min(|U|,6.42)/13)².

[A] Transfer uncapped U to close decisions, assume E[sign(score)Δ]=.8U (standardized symmetric score with mean absolute .8 and sign-orthogonal residual), constant effective runner-up mass .35 and 2473/1000 opportunities from TERMINAL-PILOT.md. Check all on new games. Parent gain model 2.473×.175×.8U. Multiply by .5 for Foul Play given opponent risk, zero for search given overlap. Add independent centered normal uncertainty per match effect, SD 1.25/1.96=.638 using DISTILL2 sampling SE merely as scale. Falsify via paired panels. These transfer priors dominate uncertainty. TERMINAL's count measures pilot decisions, not our eligibility rate. If only one eligible decision occurs, the raw parent median becomes .175×.8×1.704=.24.

[D] Normal quantiles μ±1.282σ and tails, folded normal for share (codex-check.py). Gains relative to unchanged parent in each mode.

|[D] quantity|median [80%]|P>0|P≥2|
|---|---:|---:|---:|
|rare share %|1.75 [.08,6.87]|1|.463|
|raw vs parent|.59 [−.42,1.60]|.773|.036|
|raw vs FP|.29 [−.57,1.16]|.668|.006|
|search vs FP|0 [−.82,.82]|.500|.00086|

## Q7 · Kill test

[A] Train one additional arm on identical data and schedule. Project all pointer inputs to width 48, replace GELU hidden layer by two applications of model.Block(48,4,1,[(0,14)]) with illegal keys masked, no other bias. Same zero linear 48→2 readout after each step. Same policy. Compare fixed fits on the first eligible close pair per fresh self-play game with G9s terminal pairs on the actual hidden board, holding our continuation at parent, scoring D=(loop transfer−direct transfer)×observed mean advantage, zeros retained. No training-seed generalization claim.

[D] With linear projection including bias, shared Block and biasless readout, trainables total 1025×48+6×48²+8×48+24+96=63,528. Dense MACs 14×1024×48+2(14×6×48²+2×14²×48+14×48×2)=1.116M, 3.29% of block subtotal. This gives recurrence more inference work than the two-candidate control. Rejection supports that package, not causal attribution to tying alone.

[A] Plan 20% disagreement, transfer difference .35 there, conditional second moment 13²+53²/k from KTUNE scales, independent games and normal mean approximation. Apply KTUNE's 16.7 cost ratio provisionally to close roots. Check timing, realized variance and disagreement.

[D] Minimize (16.7+.2k)(169+2809/k) by differentiation giving k=√(16.7×2809/(.2×169))≈37, simulating only disagreements. SD≈.35√(.2(169+2809/37))=2.45. For +.20 decision effect, n=ceil(((1.645+.842)2.45/.20)²)=929 games gives about 80% power. Reject null if mean D>1.645 sampleSD/√929 (one-sided 5%, expected threshold .132). A miss leaves smaller gains open. The optimum minimizes planned evaluation cost within this constant-pair design, conditional on those rates.
