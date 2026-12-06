# Two-Codex adversarial council — 2026-12-06

User explicitly reopened research and requested two Codex council members. This supersedes the historical council closure; existing scientific, account, compute and data-isolation rules still apply. Members A and B made independent proposals, challenged one another, and revised them. See [A](A.md), [B](B.md), and the linked experiment registration for detail. No battle-strength gain is claimed from the new code.

## Decisions

1. **75% against Foul Play is not a world-best certificate.** The old peak-Elo calculation gives 77.6%, under assumptions that do not identify an actual matchup. Fresh MissingNo.Zero claims also exceed the old target, at an unspecified comparable budget.
2. **The latest measured raw baseline is 61.3%, not a verified 64%.** cd@3915 improved versus cd@2030, but its Foul Play result does not demonstrate a gain. Its nominal 1,000-game run is incomplete; keep the measurement and flag the deviation.
3. **First training question: outer PPO sampling and real optimizer updates.** Preserve prior K2 KILL; test a distinct hypothesis with actual Adam steps, independent heldout battles, explicit clocks, then proper strength comparisons.
4. **First search question: correct the information structure before adding depth.** A standalone joint-private-type solver is implemented and tested. A legal battle adapter is still required; this is not a stronger player yet.
5. **Short games: diagnose fixed early decisions using continuation outcomes.** Existing final-length tables and K0's circular critic proxy do not establish the mechanism.
6. **Next feature candidate: dense hidden Tera supervision or tactical damage-mixture fidelity, separately.** Audit target coverage and decision relevance first. No bundled architectural gamble.
7. **Throughput deserves its own parity-preserving experiment.** Remove measured synchronization/dispatch costs before rewriting the simulator or replacing PPO.

## Recovered state and new evidence

The 2026-11-28 handoffs are stale. The current root ledger contains results through K6 and the December 5 cooldown pipeline. Existing user changes and untracked K5/K6/CD3915 files were preserved. Read-only cluster check at December 6 00:51 UTC found healthy G9q / G9-P4 / gen4 trainers, respectively 3.936B / 2.058B / 1.034B decisions, approximately 1,613 / 1,434 / 409 decisions/s. No live trainer configuration was changed.

| Evidence | Result | Interpretation |
|---|---|---|
| R3915, source `porygon-ws-netv2/runs/g9q-cd3915/READING.txt` | cd@3915 vs cd@2030: MUE 53.18% [51.07, 55.26], 1,000 duplicate pairs, sequential internal test; checkpoint `03920063801.pt`, md5 `e97b48fb` | More training eventually improved in-family strength. A permanent plateau is too strong a claim. |
| F3915, source `porygon-ws-netv2/runs/conf3915/RESULTS.txt` | Raw cd@3915 vs FP@200k: pair mean 61.336% [58.387, 64.286]; 494 complete pairs, 989 completed games | Different teams from F2030: no paired difference claim. Only a small descriptive change from 60.8%; not evidence of transfer improvement. |
| New independent fixed-n audit | Planned 500 pairs; pairs 495–499 absent, pair 494 incomplete; 11 missing games; one `no_accept` record | Existing wrapper labelled the run CONFIRMED despite missing n. Preserve its historical verdict, flag the protocol deviation, and require completeness in future wrappers. |
| Missing-outcome sensitivity | Across the originally planned 1,000 games, all 11 missing outcomes assigned loss/win gives 60.6%–61.7% | Identification bounds, **not confidence intervals**. Missing outcomes alone cannot make the observed point estimate 75%. They do not validate ignorable missingness. |
| Existing deployed search bot, `ns-32` | LA2(cd@2030) vs FP@200k: 61.60% [58.80, 64.40], 1,000 games | Do not silently replace this with unmeasured LA2(cd@3915). |

Audit code: [audit_fixed_benchmark.py](../../../../scripts/research/audit_fixed_benchmark.py). Reproduced directly against the remote raw logs without downloading teams or models; [JSON result](evidence/F3915-audit.json). Exit status 2 correctly identifies the incomplete run. This read-only audit does not change any historical result file. Its planned pair-ID convention applies to a single duplicate-server run starting at pair zero; sharded or resumed logs need an explicit planned manifest.

## Revisit the Jaxcalibur target

Primary source re-read: [Jaxcalibur's own write-up](https://jaxcalibur.github.io/). It reports peak ratings 2557 for Jaxcalibur and about 2341 for Foul Play, not a controlled matchup with our build. With a common stationary transitive Elo model:

`P(A beats B) = 1 / (1 + 10^(-Δ/400))`.

The 216-point difference gives **77.615%**. A 75% win rate corresponds to +190.85 Elo; under that same model Jaxcalibur would still beat such an agent about 53.6%. These are model calculations, not empirical matchup predictions. A deliberately illustrative ±100-Elo perturbation gives 66.1%–86.0% against FP; this is sensitivity analysis, **not a statistical uncertainty interval**.

The identification problems are material: selected peak ratings, different dates and opponent pools, unknown FP budgets, metagame versions, and nontransitivity. Our own FP calibration (`fpc-04`) moved the score about 3.2 points per fourfold search budget. That local measurement is not a universal correction curve.

Fresh external evidence: [MissingNo.Zero's README](https://github.com/nickgreenquist/missingno-zero), fetched December 6, now reports gen9 **71.4% ±3.0 raw / 81.2% ±2.6 with search**, about 900 battles per column. This supersedes the dossier's old 66.7%/no-gen9-search description. Exact FP iteration counts, build and pairing are not specified there, so the numbers cannot be ranked directly against our FP@200k scores. They are author-reported, not reproduced by us. Its reported 340 gen9 games/s after optimization likewise lacks enough hardware/decision-accounting detail for a direct throughput comparison.

Operational ladder: first demonstrate a reproducible improvement versus the fixed control and heldout opponent panel; then measure FP at 200k and a stronger budget; then direct Jaxcalibur evaluation when available. Only the user initiates account actions under the standing account rule. No Jaxcalibur training/distillation. A best-in-world claim requires direct and broad evidence, not an FP threshold alone. A 20-game challenge is a scouting sample, not a precise ranking.

## Why the short-game gap is meaningful but not causal

`dg-08`: 341/1,000 games were shorter than 25 final turns; win rates 53.4% versus 64.6% in the other 659. These reconstruct approximately 60.78% overall. Holding the old partition and long-game performance fixed, bringing short games to 64.6% adds **0.341 ×11.2 = 3.819 percentage points**. This is a descriptive counterfactual, not a causal bound: a changed policy can move games between groups and affect long games too. It shows why equalizing the two historical bins is not an adequate plan for 75%.

The newest F3915 log repeats the descriptive pattern: **168/330 =50.91%** below25turns versus **438/659 =66.46%** at least25turns. These are per-game rates from the incomplete run, not a paired treatment effect. Different seeds and teams prevent interpreting the change from dg-08 as a trend. [Raw-count summary](evidence/F3915-length.json).

Final length depends on teams, choices and outcome. A strong bot may win quickly; an early mistake may cause a short loss. `la2-len1`'s short-search estimate, −3.0 ±7.7 points over only 133 pairs, cannot prove search has no tactical benefit. Likewise K0 used the same one-ply value model to select and assess probes and averaged uniformly over opponent legal actions; its 17/14/11 classes are proxy winners, not independent causal error counts.

The next useful diagnostic selects states at fixed early public turns before viewing outcomes, reports games ending before selection, and estimates action differences through independent seeded continuations against several frozen policies. Randomize the candidate action while matching the state/team and continuation seed. Cluster uncertainty by original battle. Report ambiguous actions rather than forcing attribution. A hidden-world oracle is a privileged-information diagnostic and must never leak into the public actor; finite, noisy, candidate-limited continuations do not establish a rigorous upper bound. See B2 for the concrete 100–200-state, 2–4-action pilot; it requires a continuation harness, so it is **designed, not implemented**.

Possible subsequent curriculum: mixed normal starts plus independently verified tactical resets, learning KO trades, safe setup and preservation of surprise. Use normal terminal rewards and a substantial normal-start control mix; confirm in complete unseen games. No reward for prolonging games and no claim that oversampling final short losses solves the problem.

## Ranked portfolio

Ranks reflect mechanism, evidence and cost, not invented numerical gain forecasts. Unknown effects may be zero or negative.

| Rank | Intervention | First falsification / deliverable | Status and scale |
|---|---|---|---|
| 1 | PPO outer sampling / optimizer-clock audit | Production Adam steps from cloned states, same samples, explicit short tails, independent heldout games, KL/entropy/finite checks and actual seconds | K7 runnable diagnostic, maximum 2 A16 hours. No winner selected by training loss or a new arbitrary cosine cutoff. |
| 2 | Legal information-set search | Joint type game with opponent strategy shared across indistinguishable worlds; exact toy counterexamples and saddle gaps | Implemented research solver. Public-history observer, unknown-species prior and action-ID adapter remain mandatory before battle tests. |
| 3 | Independent early-turn continuation audit | Test whether alleged tactical alternatives win more in continuations, independently of the leaf critic | Designed pilot, estimated 2–8 GPU-h plus engineering, high cost uncertainty. |
| 4 | Dense Tera targets / active damage mixture, one at a time | Measure hidden-target supervision coverage or KO/order disagreement frequency against real simulator fixtures | Target audit first, estimated 0.5–3 GPU-h plus CPU simulation; a useful target is not automatically a stronger policy. |
| 5 | Semantic-preserving throughput | Profile device synchronization and full-model compile; compare loss, gradients and one-step parameters before timing | Proposed isolated performance test. Require ≥10% end-to-end speedup, warmup included separately, before deployment. |
| 6 | Properly contextual belief/event model | Compare rich legal public features with static species posterior/current heads on unrevealed information and action relevance | Distinct diagnostic, estimated 1–4 GPU-h if existing data suffices. Do not rerun species-blind K6. |

The next actual training experiment is **outer rollout 40,960→163,840**, inner minibatch 4,096 and LR7e-5 unchanged. More fresh samples per refresh differs from K2's frozen inner-minibatch gradients. Prefer independent collection blocks; four times longer trajectories are not automatically four times as much independent evidence. More Adam steps before policy refresh can increase KL and policy lag, so this is a hypothesis, not a prescribed cure. [RLC 2026 study](https://arxiv.org/html/2603.06009), particularly §5, motivates keeping inner optimization unchanged when scaling fresh samples; its environments differ from ours.

K7 separately compares inner batches 4,096 /8,192 /32,768. Production includes the 8,192-row tail at 32,768, so three epochs imply 30 /15 /6 Adam steps, respectively. K2's full-batch-only probe did not use this clock. Lower variance or less global clipping does not establish better Adam progress; Adam's moments and adaptive normalization matter. The experiment is explicitly a mechanics diagnostic, not a three-way strength tournament.

## Compute to expertise: what can and cannot be estimated

At the measured 1,613 decisions/s, 100M decisions cost 17.22 GPU-hours; at G9-P4's 1,434 decisions/s, 19.37 hours. A matched pair of 100M arms plus 5M cooldown each therefore costs approximately **36–41 A30/A40 GPU-hours**, before evaluation and any throughput change. Two seed pairs cost approximately 72–81 hours. Gen4's 409 decisions/s makes the same 100M about 67.9 T4-hours; use gen9 for expensive algorithm exploration unless generation specificity is the question.

There is no defensible finite GPU-hour forecast to world-best. Jaxcalibur's reported week on one H100 (~168 H100-hours) combines different hardware, simulator, game lengths and decision accounting. It is not comparable to 168 A30-hours. Our newest net needed about 1.885B additional main-line decisions since cd@2030 to gain 3.18 points in-family, with no established FP lift; extrapolating a linear score-per-billion curve would be misleading.

For a new fork, log time to a prespecified **heldout strength** target, total training+evaluation GPU-hours, decisions, game counts, optimizer steps, hardware, pack version and confidence intervals. Report equal-decision and equal-GPU-time comparisons separately. Use a fresh fixed-n confirmation after selecting promising settings; preserve sequential tests for internal go/no-go only.

## Optimizer, algorithm, architecture and regime alternatives

| Theme | Council assessment | Evidence needed before expensive work |
|---|---|---|
| AdamW | Keep as control; audit actual policy displacement and adaptation of moments | K2 raw gradients are insufficient. Cooldown LR and continuing-run LR must be explicit when resuming. |
| Muon / Kron / Shampoo | Plausible experiments, not established upgrades; preconditioning may amplify noise and optimizer switches can disrupt a mature model | Match update scale and wall time against tuned AdamW; exclude embeddings/scalars from inappropriate matrix updates; verify checkpoint/resume; then strength. [Muon evidence](https://arxiv.org/html/2607.16169v4) is mixed and comes from agentic LLM tasks, not Pokémon. |
| RNaD / Nash-style regularization | Better theoretical fit to imperfect-information zero-sum games than a naive greedy optimizer; no finite-compute guarantee for this neural setting | Toy simultaneous-game validation, correctly sampled behavior probabilities and legal information sets, then gen9 comparison. [Perolat et al.](http://proceedings.mlr.press/v139/perolat21a.html) does not prove that a drop-in PPO replacement improves this codebase. |
| V-trace / decoupled async PPO | Could improve utilization when actor lag is controlled; the previous actor-overlap drift is real negative evidence | Explicit policy-version/importance-ratio checks and long enough drift test. Do not repeat the failed overlap configuration. |
| Replay / auxiliary phases | Dense tactical targets may improve sample efficiency; repeatedly fitting a weak teacher can amplify its errors | Independent continuation labels or clearly better calibration/action ranking; old hard/soft LA2 ExIt remains closed. |
| Capacity, attention, memory | Larger network may help under RL, but failed wider BC does not test that. Frozen readout/history negatives are narrower than end-to-end learning | Compute-matched learning curves, adequate information in inputs, then full games. Do not spend a large fork solely on architectural resemblance to Jaxcalibur. |
| Opponent population | Single exploiter's failure is not a universal unexploitable-policy proof; nevertheless old league/search-sparring proposals lack new positive evidence | First measure an actual coverage gap across opponents. Preserve general-strength rule; no Foul Play-specific decision-rule exploitation. |
| Simulator rewrite / GPU batching | Potentially large throughput payoff but large parity and engineering burden | Profile existing costs and optimize semantics-preserving paths first; move to a new simulator only with mechanics and observation parity. |
| Current-month sets | Real deployment fidelity issue, not an excuse to change a running experiment | Freeze existing November pack in this diagnostic; December changes at a new-run boundary and paired rebaseline. |

Update-only optimizations have a hard ceiling: if updates are half of wall time, eliminating their cost entirely gives at most 2× speedup; halving update time gives 1.33×. Many `.item()` calls in auxiliary metric logging merit profiling, but their existence alone does not measure the bottleneck. Full-model compilation must preserve deterministic ID-dropout and routing, and include warmup/cache costs.

## Prior negatives remain negatives

All locked KILL/PARK/NO-GO verdicts stand. The council narrows what those experiments establish; it does not lower their gates after seeing results. In particular, K1 posterior NLL improved 38.17% but ECE failed; its species leak independently blocks deployment. K3 attention readout, K4 privileged late-fusion baseline, and K5/K6 limited history/belief probes did not justify their next stages. A new contextual model or actual-update experiment needs a new question and registration. See A/B for precise code evidence and objections.

## Execution record

- Research solver and fixed-n audit are implemented; focused tests pass. They do not alter production play.
- K7 code/launch state and results are recorded in [EXECUTION.md](EXECUTION.md).
- Main G9q, G9-P4, gen4 trainers, deployed checkpoints and public Showdown account remain as found.
- A/B challenged each other's claims directly. A withdrew any inference from gradient variance to strength; B separated solver correctness from a legal battle adapter and withdrew broad readings of history-probe negatives.
- Native agent tooling does not expose gross token accounting for this council; no fabricated usage total is reported. The old headless council runner and its closed sessions were not rerun.
