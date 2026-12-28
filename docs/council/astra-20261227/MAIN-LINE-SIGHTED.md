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
