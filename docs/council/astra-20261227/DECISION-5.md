# Decision 5: start today

Asked 2026-12-30 02:48Z with the person's own words: "why are we waiting so much? Shouldnt we start training as fast as absolutely possible as fast as possible. What does Astra think about this". Codex astra's answer, word for word:

## My answer to you

**Yes. I would accelerate training now. I was too conservative about waiting for the scheduled restart.**

We are already training continuously, with four GPUs training networks simultaneously. The other three are evaluating candidates and running the live bot. Our software currently cannot combine those seven GPUs into one training run.

What has changed is that the optimization is built, tested, and has an automatic fallback. The current machine also has the complete opponent pool, making it a good place to measure the improvement.

| | Current, measured | FAST, estimated |
|---|---:|---:|
| Decisions per second | 1,625 | 1,918 |
| Decisions per day | 140M | 166M |
| Time for 1 billion | 7.1 days | 6.0 days |

Starting now could give us approximately **35–38 million additional decisions** before tomorrow's scheduled restart, allowing for qualification and restart overhead.

## Decision 5 — start today

### 1. Fix the checkpoint watcher immediately

I found a genuine fault in `scripts/netv2_main7085/challenger.sh:13–18`.

Before any checkpoint above seven billion exists, the unmatched filename pattern `ckpt_0[78]*.pt` can reach Bash arithmetic. I reproduced the error locally. The script can fall through into the cooldown code while holding the watcher's lock.

Check that the file exists **before** parsing its number. Add an explicit exit between watcher and cooldown modes. Replace any malfunctioning watcher and verify that it is genuinely waiting for checkpoints.

This matters because the challenger must remain the first eligible checkpoint.

### 2. Restart the main trainer in place

**Authorized immediately after the next verified regular checkpoint**, expected around 6,990M. Finish any evaluation already running.

Before signalling it:

- Verify the checkpoint is readable on the home disk.
- Verify the running job's actual restart mechanism and the new source installation.
- Verify the complete local opponent inventory and record an honest `opponents:` completion line in the parent training log. `fastpool.py:139–143` requires it.
- Verify that the resumed configuration retains sighted inputs, corrected damage, optimizer, EMA, counters, pool and 10B cap.

Then use the local restart flag and one SIGINT directed at this trainer alone. Preserve allocation 1604209. Do not cancel or requeue it.

If any prerequisite fails, leave the healthy trainer running.

### 3. Qualify FAST automatically

Keep the existing 20-update warm-up and 320-update comparison. These are productive training updates throughout.

Require the registered **10% overall improvement, 5% in every repetition**, and clean numerical, opponent-loading and stack checks.

Failure means ordinary training continues. A crash means recovery with the proven implementation. No repeated attempts to force a pass.

### 4. Everything else continues

Do not interrupt SIZE, TERAMATCH, MAIN7085's matches, SIGHT reference, or the live bot. Preserve the challenger selection and all registered scoring rules. Record the trainer change in the experimental history.

Keep the outstanding BF16 measurement for the first genuinely free A40.

**My priority is now the fastest reliable training we can sustain while continuing to produce and evaluate stronger challengers.** We should pursue substantial further speed improvements when evidence supports them. Another team's published speed shows what may be possible, but we have yet to establish what our own software can achieve on that hardware.

I reviewed the local code without changing anything. The A30 speed gain remains an estimate, and the running job's restart configuration must be verified on the cluster before signalling it.

---

# Carried out

**1. The watcher.** The fault was real and already in effect: the running program sat in the cooldown's `sleep 60` and would never have kept a checkpoint; bash leaves the whole loop at the unmatched pattern. Corrected in `scripts/netv2_main7085/challenger.sh` (a name that is not a number is passed over; the watcher cannot reach the cooldown any more), tested in `tests/test_main7085.py` with an empty folder, started again 02:52Z and seen in its own wait. Noted in MAIN7085's registration.

**2. The restart**, by `scripts/netv2_sighted/fast-now.sh`, which leaves the training alone if any check fails [M]:

| Time (UTC) | |
|---|---|
| 02:59 | regular checkpoint at 6,990,030,066 decisions; 03:02 its copy on the home disk read whole (network, optimizer, average weights, counters) and equal to the original |
| 03:04:29 | the evaluation at that checkpoint ended |
| 03:04:33 | all 2,519 opponents of both disks found in the job's memory and readable, 14 frozen networks, the installed code equal to the tested one; the line `opponents: 2520 here ... missing: none` written; one SIGINT |
| 03:04:55 | the new trainer runs in the same job, with the same settings as before plus `--opp-fast all --snapshot-cache 160` and the trial |
| 03:06:20 | first update, from 6,990,030,066 on: no decision lost |

The settings had been compared beforehand by running the job's own settings file on a copy of the folder layout, and the new code had gone on from a state saved by the old code in a small training. The restart flag of the job is set again: if the trainer crashes, the same job starts the proven code (the marker `fast-attempt` is there).

**3. The measurement** begins after 20 updates and takes 320 more, about 2.2 hours with two evaluations between; `fast-verdict.json` then holds the verdict.

**4. Everything else** goes on untouched. The challenger's cooldown keeps the old code, as registered.

## The verdict, 2026-12-30 05:24Z: PASSED

320 updates, 160 with and 160 without, in the main training itself: **2,003.0 against 1,706.5 decisions a second, 1.174 times as fast**; the four repetitions 1.189, 1.163, 1.171, 1.172 (needed: 1.10 overall and 1.05 in each). An update takes 21.5 instead of 25.2 seconds, the old opponents 4.0 instead of 7.8. No opponent failed to load, no fallback from the stacked networks, all numbers finite; graphics memory at most 18.3 GB in use, 22.8 of 24 reserved, with and without alike. The faster code stays on by itself.

From 03:06 to the checkpoint of 14:16Z the training made 75.0M decisions, 1,866 a second with evaluations and the slower half of the measurement included, against about 1,625 to 1,650 before. The estimate had been 1.18.
