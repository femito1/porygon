# K7: actual PPO-update mechanics, registered before measurement

This is a new diagnostic. K2's original KILL remains unchanged. K2 differentiated
at frozen weights, never stepped Adam, and dropped tails. This experiment asks
what production Adam updates actually do; it cannot establish RL strength.

Run only in an existing A16 host allocation, never the A30/A40 training allocations.
No job is launched by this document. Freeze the runner, this document, source,
checkpoint SHA256 and Showdown SHA in an immutable run directory before execution.
Default budget: external timeout 7200 seconds for smoke and official COMBINED;
official runner deadline is the remaining budget less cleanup time. GPU smoke and
official require A16 (CPU tests are allowed). Run-level traps write FAILED if an
external timeout kills Python before it can save a verdict.
No additional allocation or trainer interruption is needed.

Parent: continuing G9q checkpoint `runs/r1/20261204-221108-1567826/G9q/checkpoints/ckpt_03935015913.pt`.
Copy it into the immutable run directory, then SHA256 it before loading or collecting.
Require saved Adam state and a non-cooldown recipe. Weights-only/fresh-Adam probes
are excluded. Validate stored collector, overlap, fp32, batch4096, micro2048,
rollout40960, 3epochs, lr7e-5, norm.5, clip.1, decay.01 before data collection.
Validate restored Adam betas(.9,.999), eps1e-5, group-specific decay equivalence,
moment shapes and finiteness before collection AND independently for every arm.
After loading moments explicitly set every group's compared LR to7e-5.

Four replicates, seed 82612061 + 1000r. Each creates independent train and holdout
collectors. Self-play both seats, pinned gen9 November pack, same frozen parent,
no pool, no shaping changes, no overlap, fp32, id dropout as in the checkpoint.
The train seed is base+0, heldout base+500. Build GAE over the full collection,
then keep its first 40960 rows. The environments are closed before the next set
is collected: train/holdout never share unfinished games or environment seeds.
Two seats of a battle are correlated; a replicate is the inference unit.

Arms: inner batch 4096 / 8192 / 32768, microbatch 2048, 3 epochs, LR 7e-5,
AdamW betas .9/.999 and epsilon 1e-5, checkpoint weight-decay groups/moments,
clip .1 and max global norm .5. Identical model/Adam/RNG starts in every arm.
Every arm sees the same training data; no gradients use heldout data.
Rotate arm order by replicate. Production ppo_update is called without a rewrite.
The short tail is INCLUDED as production does: 40960/32768 means batches
[32768,8192], so 6 Adam steps over 3 epochs, versus 30 and 15 in the other arms.
This is deliberately not an update-count-matched experiment. Record all clocks:
collected/kept rows, sample presentations, Adam steps, update seconds, collection
seconds, epoch-monitor seconds, and total seconds. Compilation/cache effects are
not removed; this eager probe is not a definitive production throughput benchmark.

Every epoch a no-gradient hook measures the first 4096 heldout rows. Final metrics
use all 40960 heldout rows. Report exact categorical KL(parent||candidate), entropy,
fixed-parent-advantage surrogate change, value MSE and training diagnostics.
Keep dropout seeds fixed in parent and candidate evaluations. Hook seconds are
separately measured; update seconds excluding them are descriptive.
The surrogate is a local diagnostic on parent states, not candidate expected return.

Decision: FAILED for exception, budget expiry, missing optimizer without explicit
fresh-Adam, hash/recipe mismatch, nonfinite metric/parameter or wrong Adam-step count.
Otherwise MECHANICS-PASS, without an automatic scientific GO or training launch.
Report each replicate and arm; do not choose a winner by a post hoc proxy threshold.
Large KL, entropy collapse or tiny movement are reasons to reconsider scaling,
not evidence that every batch-size strategy is refuted.

Optional separate outer-batch mechanics run: --arms 4096 --rollout-blocks 4,
concatenating four independently seeded 40960-row blocks (GAE computed separately).
That is explicitly independent-block outer batching, not longer single trajectories.
Never mix its results with the three-inner-arm diagnostic as one experiment.

## Ready design for the next actual RL experiment (not launched)

Primary question: independent-block outer rollout 163840 vs 40960, with inner4096,
micro2048, LR7e-5, 3epochs unchanged. Matched parent/Adam/pool snapshots/pinned pack,
identical evaluation settings, fresh environment seeds. Preserve existing deployment
bot. Keep the control's production tail behavior. No minibatch/LR/feature changes.
Freeze source and fork design before steps; independently seeded collectors, not
just four times longer trajectories, must be implemented and tested first.

One seed pair first: 100M new decisions + matched 5M cooldown per arm. Estimated
36.2 GPU-h total at 1613 decisions/s, excluding evaluation (estimate, not measured
new-arm throughput). A second independent seed pair doubles that to ~72.3 GPU-h.
No promise of expert strength follows from these budgets.

Evaluation: fixed 8000 duplicate pairs candidate vs matched control at equal100M
steps, T0.5; improvement requires lower95%>50% AND point estimate≥51.5%.
Also evaluate both at the same elapsed GPU-hour checkpoint, including collection
and optimizer time, against one fixed frozen league, using fresh duplicate seeds;
report this result separately. An equal-step gain that costs much more time does
not establish compute efficiency. Frozen league held out from opponent selection.
Then fixed200k-Foul-Play paired validation on the SAME1000 team pairs per arm,
report paired delta and interval; do not accept in-family specialization alone.
All numbers are descriptive until both seed pairs replicate or label single-seed.

Safety: production pool/NaN/entropy guards apply identically; finite-KL diagnostics
each epoch and realized policy lag/first-ratio tracked in both arms. Pre-register
any new KL-stop threshold identically from the control smoke before measuring
comparative gains; do not invent a threshold after the experimental KL is seen.
Fourfold more Adam steps before refresh can increase policy drift. If the design
cannot honor equivalent safety checks, STOP before the100M fork. This design is
reviewable but requires implementation and a separate signed immutable PREREG.
