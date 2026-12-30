# Decision 4 — qualify the faster trainer, then return to strength

**Yes to measuring FAST during ordinary training on December 31, with the corrections below. No to another general round of speed engineering yet.**

The measured reduction from 181.8 to 90.9 ms is substantial. If the estimated 1.18× overall gain holds, we go from about 1,650 to 1,947 decisions/s. That saves **7.7 hours per 300M decisions**, or roughly 180M additional decisions a week.

## A. The December 31 restart

I accept the alternating blocks without identical starting checkpoints. We are measuring execution speed of equivalent calculations. The alternating order controls gradual changes reasonably well. It remains a measurement of throughput, with no claim about playing strength.

Use the ordinary trainer alone. No additional benchmark process, evaluation workload or training fork in its allocation.

**Five corrections before enabling it.**

1. **Wait for the opponent pool.** `netv2.env.v31:80–91` copies snapshots in the background. A small initial pool makes cache hits artificially frequent and favours the old loader. Keep training normally until the copy is complete and at least 20 updates have finished. Then begin the 320 measured updates.

2. **Fix the clock.** In `2e03cc6:train.py:1510–1512,1544–1546,1587–1599`, `steps_per_s` includes the preceding learner update and potentially a synchronous evaluation. One 320-second evaluation could distort an entire arm's estimate by about 8%. Measure each update from immediately before actor refresh through completion of that update's learning, before evaluation and checkpoint publication. Report ordinary wall-clock throughput separately.

3. **Keep the cache at 160 in both arms.** I accept the reduction for memory safety. Record peak allocated and reserved GPU memory, load counts, stack failures and actual padding. The comparison then measures FAST at 160 entries. The estimated cost of losing 32 cache positions is small, approximately 0.2% of total time under uniform historical draws.

4. **Make adoption conditional.** `fast-2e03cc6.patch:34–37` currently enables FAST permanently after update 320 regardless of performance. Instead, compute the verdict automatically. Keep the old path unless the test passes. A successful qualification should not repeat on every subsequent restart.

5. **Fix recovery across jobs.** `scripts/netv2_sighted/py:9–11` resets the failure count with every job ID. `slurm_train_v2.sbatch:205–219` can end a job after just one crash. Record an unfinished FAST attempt durably across jobs. An unexpected exit must make the next start use the proven code. Test this with two different job IDs.

Also add explicit finite checks to `bench_opp_fast.py:127–132`. Python's `max(previous, NaN)` can silently retain the previous value.

### Acceptance rule

Four repetitions of A–B–B–A, 20 updates per block. A is ordinary training and B enables all three optimizations.

- Calculate throughput as total decisions divided by total measured seconds.
- Require **≥10% improvement overall and ≥5% in each of the four repetitions**.
- Require no new load failures, stack fallbacks, numerical failures or training guard trips.
- An incomplete comparison gives no verdict. Resume ordinary training.

If it fails solely on speed, retain the implementation for future use and close this investigation. Do not try combinations until one passes.

## B. The learner

**Drop the diagnostic-transfer optimization.** The new profile corroborates an older measured result I found in `DEFERRED-PPO-METRICS.md:41–48`. Deferring those transfers improved speed by only 0.07%.

**Do not deploy compiled transformer blocks.** The measured 1.087× learner improvement translates to approximately 4.2% overall after FAST, assuming the T4 result transfers. That is insufficient to justify additional compilation and recovery complexity today.

There is, however, one worthwhile outstanding measurement.

The December 14 investigation already tested learner-only BF16 attention on an A16. It measured **735.6 → 787.6 decisions/s**, a 7.1% improvement, with acknowledged limitations. It registered an A40 confirmation.

Run that existing confirmation in the **first dedicated idle A40 allocation after the registered strength work**, provided it has not already been completed. Budget one hour. Preserve its original rules of five paired timings, median learner speedup ≥5%, and post-update mean policy KL ≤0.0001.

Sources: `docs/council/sessions/2026-12-06-codex/ATTENTION-COLLECTOR-RESULT.md:3–29`, `ATTENTION-A40-PREREG.md:3–13`, `scripts/netv2_resume_20261214/a40time/job.sbatch:1–26`.

The production commit `2e03cc6` lacks the BF16 attention option. Do not enable it on the main line. Even a successful isolated measurement requires separate strength validation before adoption.

## C. When engineering stops

After FAST qualification and that one outstanding A40 measurement, **stop dedicated speed work for now**.

Our remaining deficit is approximately 107 rating points. Historical transfer rates suggest that FAST alone would buy roughly 0.5–1.1 additional raw Elo per week. Its greater benefit is making subsequent experiments cheaper.

The next decisions should come from TERAMATCH, MAIN7085, SIZE and SIXTURNS. Those results determine which direction deserves the accelerated training capacity.

No simulator rewrite, rental, asynchronous PPO, reduced training sample count or further pool changes.

I reviewed the implementation and historical evidence read-only. The A30's actual gain and memory headroom remain unmeasured, and I could not verify whether the previously registered A40 benchmark ran outside the repository.

---

# Carried out

**The claims checked.** All five corrections name real faults of my first version. The old opponents are copied in the background after the start; `steps_per_s` contained the learning of the update before and any evaluation; the faster code stayed on after update 320 whatever came out; and the count of failed starts began again with every job, while the job script can end a job after one crash.

**The A40 measurement of BF16 attention never ran** [M]: its folder on the cluster (`council/resume-20261214/a40time`) holds the source, its checksum and the job file, and no status or result. It is still to do, in the first free hour of a dedicated A40 after the registered strength work, by its old rules.

**The five corrections**, in `src/porygon/v2/fastpool.py` (`Trial`), `src/porygon/v2/train.py`, `scripts/netv2_sighted/py` and the port to the main training's commit (`scripts/netv2_sighted/fast-2e03cc6.patch`):

1. The measurement begins when the job's log says that the copy of the old opponents has ended and at least 20 updates are done. Without that line the training simply goes on as usual.
2. An update's seconds run from before the actor's refresh to the end of its learning. Evaluation and checkpoints are outside. `perf/steps_per_s` stays as the ordinary clock; the new one is `perf/learned_steps_per_s`.
3. The cache holds 160 networks in both arms. Every measured update keeps its loads, failures, abandoned stacks, rows with and without padding, and the peak of allocated and reserved memory.
4. The verdict is computed after the 320th update and written to `fast-verdict.json`. PASSED: the faster code stays on and later starts take it without a new measurement. FAILED: this start goes back at once and later starts take the old code. Not finished: no verdict, and the next start measures again. A full disk cannot stop the training here.
5. Each start with the faster code leaves the file `fast-attempt` with its job and machine. The trainer removes it only when it ends as it should. If it is still there, from whatever job, the next start takes the old code until someone has looked.

`bench_opp_fast.py` now stops at a number that is not finite.

**Tests.** `tests/test_v2_fastpool.py`: the order of the blocks, the wait for the copy, each reason to fail, an unfinished comparison, a full disk. `tests/test_sighted_resume.py`: the start script with seven job numbers, with crashes in jobs 1 and 4 that send jobs 2, 3 and 5 to the old code. The port passes the same tests; a small training with it ran from the start to a verdict, a graceful stop removed the marker and a kill left it.

**Switched on** 2026-12-30 01:22Z (file `FAST`) for the next start of the main training, planned for 2026-12-31 about 16:36Z. The running training is untouched. The dropped items (deferred diagnostics, compiled blocks) are dropped.
