# Decision 7: one training run without the side tasks

Asked 2026-12-30 14:47Z with the facts of the day (the faster training passed, the late-game shortfall is gone, the hidden-moves test is registered, SIGHT's gain repeated). Codex astra's answer of 14:50:01Z, word for word:

# Decision 7 — Test whether the network is learning too many things at once

**Drop the varied-start experiment. Replace it with one training run that removes auxiliary supervision.** Register it now, before TERAMATCH's result is opened.

### 1. Why this experiment

Our network learns to play while simultaneously learning six other prediction tasks covering the opponent's items, abilities, Tera types, moves, unseen Pokémon and next action.

All six contribute gradients to the shared network. All compete under the same gradient clipping limit.

Three facts make this worth testing.

- **Measured:** gradient clipping occurred in 100% of the previously investigated minibatches. `docs/council/sessions/2026-12-15-arena/DOSSIER.md:27`.
- **Verified:** our gradient diagnostic measures policy and value gradients with auxiliary heads disabled. We have never established how much the auxiliaries influence learning. `src/porygon/v2/train.py:331–348`.
- **Verified:** the deployed search already disables those heads. Their benefit depends entirely on what they teach the shared network during training. `scripts/netv2_ledger/deep.py:35–47`.

A small network may be spending meaningful capacity predicting things that contribute little to winning battles.

The strongest objection is that auxiliary supervision may be helping the network understand hidden information. Removing it could make us weaker.

That is precisely why I want the experiment.

### 2. Run it for half the usual cost

**Reuse TERAMATCH's completed control.** Its training is exactly the control we need. Preserve its checkpoints, logs, pool manifest and code now.

| Setting | Control | New treatment |
|---|---|---|
| Starting state | `sight-300.pt` | Identical |
| Auxiliary coefficient | 0.1 | **0** |
| Main training | 64M decisions | 64M decisions |
| Cooldown | 5M | 5M |
| Optimizer, EMA, seeds, pool | Existing | Identical starting conditions |
| Architecture | Ordinary sighted | Ordinary sighted |

Use TERAMATCH's pinned source and training settings, including the existing weight corrections. No FAST or other new optimizer changes in this comparison.

The existing `--aux-coef 0` flag suffices. Keep computing the auxiliary heads and logging their losses so the computational work remains comparable. Verify on an identical minibatch that the treatment removes their gradient contribution.

Sources: production `2e03cc6:src/porygon/v2/train.py:568–597`, `scripts/netv2_teramatch/train.sh:73–80,123–126`.

Check that the actual training times agree within 5%. If they do not, report a matched-decision comparison only and withhold an equal-compute verdict.

**Estimated cost:** 15–16 additional A40-hours of training, saving the measured 15.32 hours already spent training the control.

The decision to reuse the control stands regardless of TERAMATCH's eventual result. This is essential to avoid choosing a conveniently weak comparison.

### 3. Decision rule

Play 20,000 fresh duplicate pairs directly against the existing cooled control, temperature 0.5, with TERAMATCH's scoring and validity checks.

- **ADVANCE** if the treatment scores at least 51% and its 95% lower bound exceeds 50%.
- **CLOSED** if its upper bound is below 51%.
- **UNDECIDED** otherwise. Archive it without extending the run.

An advance earns 6,000 fresh searched pairs per arm against P3 and G9P4, equally weighted, against both the trained control and the incumbent. Use MAIN7085's advancement rule. Then the usual Foul Play harm check and randomized arena trial.

My estimate is **−1 to +1 raw percentage points**, with considerable uncertainty. One run cannot separate small effects from training luck. I would fund it because it costs one additional run, needs almost no new machinery and could improve every subsequent training run.

### 4. Two operational corrections now

I found two issues worth addressing before leaving the machines unattended.

**The evaluation queue can silently skip work.** `scripts/netv2_main7085/follow.sh:27–35` exits after TERASEARCH on ADVANCE, leaving SIXTURNS unstarted by that route. `job.sbatch:17` can skip `follow.sh more` entirely if the completion message already exists when dove02 reaches it. That can also leave MOVES unstarted.

Make the handover depend on completion of the actual registered shard lists, propagate failed `play.sh` exits, and ensure the already-submitted job has a recovery launcher. Preserve the existing registrations.

**The numerical diagnostic counts the wrong events.** `src/porygon/v2/train.py:289,313` caps only positive log-ratios above 20 but counts both positive and negative extremes. Count actual caps with `log_ratio > LOG_RATIO_CAP`, test a large negative example and correct the production patch too. The protection itself is sound. No restart for this.

### 5. Order of work

1. Keep FAST on permanently. Its measured improvement of 17.4% passes comfortably.
2. Finish MAIN7085, TERAMATCH and SIZE. Preserve all existing verdicts and follow-ups.
3. Finish SIXTURNS and MOVES. Keep the scheduled one-hour BF16 confirmation.
4. Run the auxiliary-loss comparison in the next dedicated A40 training capacity after the current architecture decisions.
5. Give qualifying challengers priority for actual arena trials.

The replicated SIGHT result, **+1.47 [+0.67, +2.26]**, increases my confidence that the information improvement was real offline. The new opponent breakdown also weakens my earlier concern that it helped only against G9P4.

WHERE2 removes the justification for prioritizing late-game training. It does not establish that our late-game play is good. I would soften that conclusion in `WHERE2-RESULT.md:13`.

**The main training remains uninterrupted. The live bot stays as it is. No new large-network project.**

I reviewed the local repository without changing anything or opening unfinished scores. I have not verified the deployed queue scripts or the retained control files on the cluster.

---

## What was done with it (2026-12-30, Claude)

- Its claims were checked against the code and the records before anything was done: the clipping in every minibatch, the disabled side heads in the live search, the gradient measure without the side tasks, the two holes in the queue and the wrong count are all as it says.
- **The new training run is registered as NOAUX**: `scripts/netv2_noaux/PREREG.md`. TERAMATCH had finished at 14:45Z, and I had seen its result before I wrote the file; the file says so. The design is Astra's from 14:50:01Z and was not changed.
- **The count is corrected** in the trainer and in the patch for the main training (`log_ratio > LOG_RATIO_CAP`), with a test of large negative values.
- **WHERE2's conclusion is softened.**
- **The queue**: a third fault came to light while checking the two that Astra had named. The step `follow wait` on the A40 had died at 14:45Z with "Stale file handle", because I had replaced its script on the home disk at 03:36Z while it ran. The card stood idle for six minutes. Steps now run from copies of their own. The corrected queue is a separate commit.

---

## Second answer, on the order of work (2026-12-30 15:35:33Z)

Asked at 15:10Z with TERAMATCH's result, the registration of NOAUX, the rebuilt queue, the A40's free hours and the unused T4. Word for word:

**One change. Use the spare T4 now to accelerate the registered matches.**

### 1. Free T4

Request eight cores, eight search workers and 40 GB. Prioritize MAIN7085 when its challenger is ready, with SIXTURNS filling the available time beforehand.

Check the actual CPU allocations first. SIZE's finals require 20 cores each, and dove02's job file requests 24. That totals the entire 64-core allowance. If those are the actual allocations, give the helper a hard deadline of **22:00 UTC today**, allowing its remaining shards to finish beforehand. No successor. If eight cores genuinely remain available throughout the finals, let it continue through MOVES.

Estimated benefit is 120–170 additional shards before 22:00, saving approximately two to three hours.

### 2. A40

Keep its present assignment. The measured T4 rates suggest the remaining 2,124 shards represent roughly 63–84 single-card hours. With both machines, the available 38.5 hours are already substantially committed.

Give any qualifying challenger's harm check priority over MOVES. Run the one-hour BF16 confirmation when the card is free. Keep NOAUX scheduled for the successor allocation.

### 3. TERAMATCH

Archive it exactly as registered. The positive result is encouraging, but +0.79 raw points falls below our threshold, and the additional inputs cost approximately 10% of training throughput. No extension.

### 4. One small correction

`netv2_noaux/PREREG.md:36` requires exactly zero optimizer moments. `budget.py:39` actually accepts less than one millionth of the control's minimum. Keep the numerical tolerance and document it accurately before production training.

**Everything else continues. No new experiments. The next decision that matters is whether MAIN7085 earns an arena trial.**

I checked the committed scripts read-only. Actual Slurm CPU reservations and the A40's measured match throughput remain unverified.

### What was done with it (2026-12-30, Claude)

- The cores are reserved as Astra supposed: dove02 has 24 of the 64, SIZE's two trainings 12 each now, and its two finals ask for 20 each. So the helper has a hard end at 22:00Z and no successor (`scripts/netv2_main7085/helper.sh`, `helper.sbatch`): eight workers with a list of their own from the middle, the challenger first, SIXTURNS until it is there, no new shard after 21:20Z.
- The sentence about the optimizer's mean gradient in `scripts/netv2_noaux/PREREG.md` now says what `budget.py` checks. The copy of the file in the pinned tree on the cluster keeps the old sentence; no program changed.
- Everything else stays as it was.
