# The main training sees its own Tera types from now on: Codex's decision, word for word (gpt-6.3-astra, 2026-12-28, 14:24Z)

Asked with facts only: TRIAL 3 level (+0.02 [-3.53, +3.58]), SIZE's first look (+0.38 raw), and the main line's trainer killed by the job's memory limit after 30 hours; its successor, at whose start the change was planned, had died because the shared disk was full, and a third job had gone on blind.

**A. Make G9q sighted now, inside job 1604012.**  
**B. Compact the historical opponent pool again and raise the successor to 128 GiB.**  
**C. Keep the research plan and every registered decision rule.**

### A. Restart now

The original reason to wait was to avoid interrupting a healthy training job. The memory failure changes that calculation.

At the measured 1,500–1,650 decisions/s, switching now saves approximately 36 hours against the original date, or 66 hours against waiting for this allocation to end.

Before signalling the trainer:

- Prepare the corrected damage code and `--own-tera-visible` settings for this restart and every successor.
- Verify the restart path works with the shared disk full. Reuse the local pool.
- **Check the step cap.** The last documented cap was 7B (`docs/thesis/timeline.md:194–195`). At 6.783B, that would stop training before the first sighted milestone. Raise it to at least 8B if necessary.

Have the trainer finish its update. Preserve and verify a recoverable blind checkpoint outside tmpfs. Resume the latest uncooled state with optimizer, EMA, counters and opponent pool intact. Keep historical blind opponents blind. No architecture or learning-rate changes.

The first sighted milestone is **300M additional decisions**, approximately 51–56 training hours after conversion, excluding evaluation and interruptions. Cool a separate copy and evaluate it against the incumbent while training continues.

### B. Memory

We already solved much of this problem on December 14.

`scripts/compact_snapshot_pool.py:1–9,45–78` preserves the newest 128 snapshots and stores older opponents' weights in FP16. The previous test measured a score change of 0.00 [−0.51, +0.51] and slightly faster loading (`docs/council/sessions/2026-12-06-codex/SNAPSHOT-BATTLE-PARITY-RESULT.md:3–43`).

| Action | Estimated benefit |
|---|---:|
| Compact the approximately 733 additional eligible snapshots | 8.5 GB |
| Raise successor from 96 to 128 GiB | 32 GiB |
| Disable the CPU snapshot cache if currently 200, with pool already in tmpfs | Approximately 4.6 GB of weights |

Do the compaction during the restart if practical. Only compact local files with verified durable originals. Leave frozen opponents, checkpoints and shared originals untouched. Preserve every opponent and its sampling probability. Avoid copying the entire pool again from shared storage.

If checking the originals is slow, proceed with the sighted restart and disable the CPU cache first.

Record anonymous memory, tmpfs usage and the job's remaining headroom every five minutes. Trigger a graceful save and restart if unreclaimable usage reaches 88 GiB for two consecutive readings. Prevent repeated restarts if memory fails to fall. Preserve the monitoring across successors.

The corrected 30-hour failure makes this urgent. At the reported pool growth, only about 1.4 GB was added during those 30 hours. The pool explains the narrow margin. The cause of the remaining growth or peak is unknown.

### C. Results

**TRIAL 3:** SIGHT plays. The scientific verdict is undecided. The measured +0.02 [−3.53, +3.58] is compatible with both the offline improvement and no improvement. It gives me no reason to discard information that the player legitimately possesses. I would spend no more arena battles resolving this particular comparison.

**SIZE:** Continue GO2. The larger network's measured +0.38 raw despite training at roughly half the speed is mildly encouraging. It is smaller than the estimated between-training variation and says nothing decisive about the cost of fewer search worlds. Keep the searched final, repeat requirement and 5.8M incumbent. No 70M commitment.

COUNTER, TERAMATCH, SIGHT references and concurrent arena qualification all proceed unchanged.

**My priority is getting the next genuinely stronger challenger ready.** Switch the main line today. Protect it from another memory failure. Let the registered experiments finish.

I reviewed the repository and historical incidents read-only. I have not inspected the current cluster configuration, CPU cache setting, available backup files or actual memory growth. The memory savings are estimates until measured.

---

## What was done, and what went wrong

- **Step cap:** Codex was right, the trainer ran with `--total-steps 7000000000` at 6.785B. Now 10B.
- **14:37:37Z, switched inside job 1604012**, last blind state 6,785.6M steps (sha 9dd1f658d3820121, kept with its optimizer in `~/porygon-runs/main-blind`). **The new trainer died within 30 seconds and the job with it: my mistake.** The code on the home disk lacked the `fastenv` folder that belongs beside `src`. No decisions of training were lost, but 66 hours of an allocation were given up.
- **The successor died within one second** (0:53): Slurm could not create its output file on the full shared disk. All queued jobs (bot, Tera comparison, SIZE's finals) now write their output to the home disk.
- **128 GiB is not possible:** the cluster's rule `QOSMaxMemoryPerNode` refuses it (`sbatch --test-only` had accepted it). The line goes on with 96 GB, without the second copy of old opponents in the trainer's memory.
- **14:42:27Z, job 1604161 on hopper (A30, 96 GB)** started from the last blind state (`scripts/netv2_sighted/newest.py` picks the state with the most steps).
- **15:12Z, the job itself could not go on:** its helper script could not open one log file on the full shared disk and would have ended the job after ten minutes. The batch script was paused and the repaired job script started as a step of the same allocation (`scripts/netv2_sighted/run-in-job.sh`). If that step ends, the allocation has to be ended by hand so that the successor starts.
- **15:17:24Z: first sighted updates**, from 6,785.69M steps, inputs v2.2a, optimizer and counters kept: entropy 0.62 to 0.67, KL 0.010 to 0.011, clip 0.17 to 0.20, no plain loss (plf 0), about 2,000 steps/s at the start (blind before: about 1,600). The entropy guard took its baseline from the first five updates (cap 0.979).
- **15:59:22Z: the job was requeued by our own watch, after 42 minutes of training; Claude's workaround was the cause.** The job script requeues itself when `train.log` is silent for 45 minutes. A small helper keeps that file fresh; the paused batch script had started it, it ran under the login node's limit of 100 processes and died when the trainer started its workers ("fork: Resource temporarily unavailable" in the log, which Claude had read and called harmless). Its marker file kept the repaired script from starting another one.
- **16:02Z to 16:24Z: twelve restarts failed, each within a minute or two:** jobs submitted from the login node inherit its limit of 100 processes, too few for the trainer. The brake against such loops counts the starts in a file on the shared disk, which was full, so it saw none. Each left 8 GB on hopper until its `/tmp` was full. The person allowed deleting them (and such leftovers from now on); checked first: only copies of old opponents and short logs.
- **16:36:03Z: job 1604209 on hopper** goes on from 6,790.04M steps, the checkpoint that the memory watch had put on the home disk at 15:54Z. Lost: about five minutes of training and 37 minutes of the card.
- **Fixed:** the job script raises its process limit first thing; netv2.env v29 counts the starts on the home disk (tested: the third start in a row queues no successor, before it queued one every time); `run-in-job.sh` lets the heartbeat start again. The Tera comparison waits as job 1604210 with the same script; every log and the servers' logs are on the home disk.
- **Not done yet:** making the 732 old full-size opponents small. They are being copied to the machine first (156 of about 2,440 at 15:20Z); until then the old opponents drawn are the recent ones.
- **Memory watch** `scripts/netv2_sighted/memwatch.sh`: every five minutes programs, files and room to `mem.log`; at two readings in a row within 8 GiB of the limit the trainer saves and starts again, once, until memory has fallen; the two newest checkpoints also go to the home disk.
- **Code:** that of SIGHT (2e03cc6) with the corrected weight steps in `damage.py`, nothing else. Settings compared with SIGHT's: the same.

---

## Codex's review of these changes, 2026-12-28 16:43Z (word for word)

It was given the facts above, the scripts and the settings file, and three questions: is anything wrong or unsafe for the next three days, does anything change its decisions or their order, and is there something to do now that nobody does.

**Keep 1604209 running. Do not restart it to implement these fixes.** The sighted conversion stands. My concern for the next three days is preserving training and evaluation work through another storage failure.

### 1. What needs fixing, in priority order

**Critical — local checkpoints accumulate indefinitely.**  
`slurm_train_v2.sbatch:154–157` prunes `run/checkpoints`, but `netv2.env:390,1438` puts G9q's checkpoints in `run/G9q/checkpoints`. The cleanup misses them even when the mirror succeeds.

At 1,500–2,000 decisions/s and one checkpoint every 5M, I estimate 78–104 checkpoints over 72 hours. At approximately 94 MB each, that consumes another **7–10 GB**, plus approximately 4–5 GB of new opponent snapshots.

Fix the path. Retain the newest two local checkpoints and remove older ones only when their durable copies are verified and the applicable deletion permission exists. For the current job, measure the actual growth immediately. A trainer restart cannot recover memory occupied by these files.

**Critical — SIZE can lose unsaved training work.**  
`scripts/netv2_size/train.sh:22–23,28–34,63` can retain unsaved checkpoints after a failed mirror, then delete their directory on the next launch because `ws-size-*` also matches `ws-size-run-*`. The exit trap also removes the local pool before establishing that its new snapshots are safe.

Check the installed `train4.sh` for this behaviour now. Compare local and durable checkpoint counters and snapshot inventories on both arms. Protect any missing files before another launch. Preserve the registered training and timing rules.

**High — the home disk is the next bottleneck.**  
Measured free space is 6.4 GB. I estimate TERAMATCH alone will require roughly 3.5–4 GB additional space from its retained checkpoints, finals and opponents (`netv2_teramatch/train.sh:31–38,92,116–121`). SIZE finals, COUNTER, logs and arena records compete for the remainder.

Prepare a three-day storage budget now. Maintain at least 1 GB emergency headroom after projected writes. If that fails, obtain approval for specific verified redundant files before TERAMATCH starts. Protect the arena and main checkpoints first.

**High — an interrupted TERAMATCH can block its successor.**  
`netv2.env:141–150,1294,1349–1350` renames the command to `INLINE_CMD.running`, then refuses a successor while that marker exists. A machine failure leaves the marker behind even if TERAMATCH successfully rearmed itself. The successor exits without chaining.

Give this exact, known TERAMATCH command a recovery path through its existing lock and durable state. Keep the refusal for unrelated interrupted commands. Test a hard interruption and a failed marker rename.

**High — the restart-loop brake still has bypasses.**  
`netv2.env:1364–1368` ignores a failed JOBSTARTS append. `slurm_train_v2.sbatch:63–68` can independently submit another job after the watchdog already queued one. A failed Python import is also interpreted as a broken GPU.

Require a verified start record before automatic resubmission. Use one successor mechanism. Check the actual Python tree, `fastenv/js/host.js`, tables and process limit before launching. `nv2_sighted:363` still omits the dependency responsible for today's first failure.

**Medium — heartbeat and emergency restart handling.**  
`netv2.env:392–397` trusts a marker without checking whether the heartbeat process is alive. A same-node requeue can inherit it. `run-in-job.sh:5` kills every matching Showdown server belonging to this user on that node. Replace the marker with a live-process check and restrict termination to the job's own server ports. Retire the workaround from normal operation.

### 2. Decisions and order

- **Arena first.** Three lanes already qualify. Choose five only if it passes every existing limit and reaches **271.92 battles/hour** in the same mock, the agreed 20% improvement. Otherwise use three. Restore SIGHT promptly and ask the owner for the corresponding account setting.
- **Keep the main line sighted.** No rollback. Keep CPU snapshot caching off and the 96 GiB allocation. Compact the old snapshots as soon as their originals are verified.
- **Continue COUNTER, SIZE and SIGHT reference unchanged.** TERAMATCH remains approved subject to the storage and recovery fixes above.
- The next main-line milestone remains **7,085.6M decisions**. At the observed speed range, approximately 41–55 more training hours from 16:40Z, excluding interruptions.

### 3. One thing I want added now

**Make opponent restoration representative from the beginning.**

At 347 of 2,440 snapshots, only 14.2% of the historical pool was available. The current newest-first copy (`netv2.env:80–84`) temporarily concentrates both halves of snapshot sampling on recent opponents.

For future starts, restore the frozen opponents and newest four first, then copy the remaining history in a deterministic shuffled order. Preserve modification times. Record the available count and missing files. On this job, let the current copy finish.

I would also reserve a separate durable copy of the latest G9P4 state before its allocation ends. TERAMATCH currently looks for it on the failing shared disk.

**The research plan survives. The operational priority changes.** Spend the next engineering effort ensuring that a full shared disk, a dead helper or an interrupted job cannot undo hours of progress. No new research experiments until those recovery paths are secure.

I checked the supplied settings and repository scripts read-only. Bash syntax and ShellCheck passed. I did not inspect running processes, deployed `train4.sh`, actual checkpoint sizes or unfinished scores. The disk projections are estimates and need immediate measurement.

### What was done about it (Claude checked each claim against the code; all of them hold)

- **SIZE:** true, and worse than an estimate: at 16:44Z three checkpoints (small 5,850.0M and 5,855.0M, big 5,775.0M) and four snapshots existed only in the two machines' memory, because the full shared disk had refused them (its newest snapshots are of 13:37Z and 13:38Z). Since 16:45Z `scripts/netv2_size/safe.sh` runs beside each training and keeps the newest checkpoint and those of the four newest snapshots that the shared disk lacks on the home disk (0.8 GB at most). `train.sh` no longer deletes what a trainer wrote, saves new snapshots before it copies the pool again, and gives up its copies only when the shared disk has them. The two trainings themselves were not touched; the repaired script is for a second start. Training and timing rules unchanged.
- **Checkpoints in memory:** true. The job script now also looks into the lineage's folder and removes older ones only when the copy on the shared disk reads the same. It holds from the next job on. In the running job they grow by about 3 GB a day; at 16:41Z programs held 12.1 GB and files 8.5 GB of 96.
- **Tera comparison cut off:** true. Settings version 30: exactly its command may start again after an interruption, also when no file can be renamed; any other interrupted command still stops the run.
- **Brake:** a start is looked up after it is written, on the home disk first, then on the shared one; without a record no successor is queued by itself. A broken card changes the waiting successor instead of submitting a second job; code that does not load is no longer taken for a broken card. The sighted start also waits for `fastenv/js/host.js`, its tables and the vocabulary.
- **Heartbeat:** its file now holds the process number, and the silence watch reads the trainer's own log too, so a dead helper cannot requeue a healthy training. `run-in-job.sh` is marked for emergencies and stops only its own server.
- **Opponents:** frozen ones and the four newest first, then one fixed mixed order; the number present and the missing names go to `train.log`. The running job finishes its copy newest first, as decided.
- **G9P4:** its newest state is copied to the home disk every five minutes (`scripts/netv2_sighted/keep_newest.sh`), until its job ends.
- **Home disk:** 5.5 of 12.0 GB used at 16:44Z. Expected in three days: Tera comparison 3.5 to 4 GB (Codex's estimate), SIZE's second copies up to 0.8 GB, logs and the bot's results well under 0.1 GB: about 1.1 to 1.6 GB would be left. The person has been asked for 2.5 GB of rehearsal files that nothing uses.
- **Installed 16:59Z** after a dry run of 217 checks with the same outcome as before (207 as expected, 10 known deviations from the old recipes): the successors are now 1604229 (main line) and 1604230 (A40, Tera comparison), both with the repaired script; settings version 30 go onto the shared disk as soon as it takes them (version 28, which already runs the Tera comparison on a full disk, is there).
- **Arena:** three battles at once pass, five fail (p95 8.52 s, 200.6 battles an hour, below the 271.92 that Codex asks for). SIGHT is online again since 16:58Z. Its move of 12-29 goes straight to its next own job (`scripts/pkmnbot/live/move.sh`), no longer by way of a training machine; its recordings go to the home disk.
- **17:21Z, with the person's yes:** the two rehearsal folders are deleted (their small logs stay in `~/porygon-runs/rehearsal-logs`); 3.6 of 12.0 GB of the home disk are used, so about 3 to 4 GB should be left after the Tera comparison and SIZE's copies. Beside job 1604209 a helper (`scripts/netv2_sighted/prune.sh`) removes older checkpoints from memory once their copy on the shared disk reads the same; until now that disk has not taken this job's folder at all, so nothing is removed yet and the newest two stay on the home disk.
- **Memory of job 1604209:** the 38 Node processes (the simulator) hold 16.8 GB after 45 minutes and grow by about 5 GB an hour; each of the 28 workers may grow to 2 GB before it has to clean up. With all old opponents copied that could reach the limit, which would explain the kill after 30 hours; the watch then saves and starts again in the same job.
- **Shared disk, measured 17:51Z:** 842 GB are ours (one count over everything, linked files once); "roughly 560 GB" in the facts given to Codex at 16:41Z was wrong. Largest: the main line's runs 344 GB, the A40's 177 GB, gen 4's 72 GB, experiments (`council`) 121 GB, data sets and raw data 56 GB. 121 GB are extra copies of files that already exist elsewhere, 109 GB of them in finished runs and one old test folder. Every new job copied the whole history of opponents (39 GB) once more: the job script now links what the last folders hold. Successors with it: 1604276 (main line) and 1604277 (A40).
- **Old opponents compacted, 21:27Z to 21:31Z (decision B of 14:24Z):** all 2,427 old opponents had arrived in job 1604209, each with an original of the same size and time on the shared disk. 744 were still full size and are now in half precision; the newest 128 stay full size, frozen opponents, checkpoints and originals are untouched. The files in the job's memory fell from 40.1 to 31.8 GB, room to the limit is 36.3 GB, and the training went on at about 1,650 steps/s. The two snapshots of the short job 1604161 are in the pool too. The programs grew from 16.8 GB (17:21Z) to 28.9 GB (21:26Z), about 3 GB an hour and not 5 as estimated from the first 45 minutes: at that rate the watch restarts the trainer in the morning of 12-29.
- **New opponents have a second copy, 21:30Z:** the shared disk has refused the folder of job 1604209 since its start, so the opponents saved since 6,787.5M (13 by then) lay only in that machine's memory and would have been missing from the next job. `scripts/netv2_sighted/keep_pool.py` now writes each new one to the home disk in half precision, reads it back and compares it (12.5 MB each, about 2 GB until 12-31, stops at 2.5 GB, removes nothing). Settings version 31 starts it in every later job and takes the opponents from there as well.
- **Version 31 checked:** the dry run of a job start gives the same outcome as with version 30 (207 as expected, the same 10 known deviations), and five tests cover the second copies and the restore. It goes onto the shared disk as soon as that takes it; version 30 is there until then.
- **12-29 16:00Z:** the programs' memory grew to 42.0 GB by 10:27Z and has stayed there since (room 22 GB); no restart was needed, and the growth was the simulators filling up to their own limit. The shared disk took the folder of job 1604209 during the night: all checkpoints up to 6,920.0M and all opponents are there.

**2027-01-01 21:01Z: room for the second copies.** Since 06:13Z the limit of 2.5 GB on the home disk was reached, so opponents from 07,332.5M on lay only in the machine's memory. `poolmove.sh` (login node) now turns a copy into a link as soon as the shared disk has the same bytes, compared byte for byte, and brings copies there itself when that disk takes them; `keep_pool.py` counts only what really lies at home. The step was replaced in the running job (the training itself was not touched), and the missing opponents are being kept again.
