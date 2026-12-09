# Matched dense-Tera trial: launch record

Status at2026-12-06 18:05UTC: **treatment training is running; no strength result**.
The binding protocol is [TRAINING-PREREG.md](../../../../scripts/netv2_dense_tera/TRAINING-PREREG.md).
The earlier preparation document remains a historical draft.

## Actual launch [M]

Existing A40 job1567793/gpuvm33 saved G9-P4 at2,143,005,231decisions at17:29:48UTC,
then parked it. Treatment DTE started at17:31:54 from continuing parent3,935,015,913,
with full model/Adam/EMA/counters restored. Treatment then control each run100M additional
decisions plus5M cosine cooldown. Only opponent-Tera auxiliary target source/coverage changes.
Main G9q/A30 and gen4/T4 continue unchanged. Completion or failure returns to G9-P4;
existing successor1574753 and the allocation deadline remain in force.

Evaluation job1575733 was submitted held at17:29:36:8000duplicate pairs/16000games,
excluding the separate2-pair smoke. Both finals must pass flags/counters/provenance checks
before automatic release. Strict audits require all expected pairs, games, seeds and metadata.
There is no automatic deployment. One training seed yields conditional match uncertainty;
a second seed and independently registered external validation are still required.

Experiment root on the cluster:
`/vol/bitbucket/fr1226/porygon-ws-netv2/council/dense-tera-20261206`.
Live treatment log: `/tmp/ws-netv2-1567793/run/DTE/train.log` on gpuvm33;
mirrors are under `runs/g9/<job-directory>/DTE`.

## Frozen inputs [M]

| Artifact | Identity / SHA256 |
|---|---|
| Source | main8755af2; isolated read-only `code/` tree |
| `CODE.sha256` manifest | `ada1515ce959a7360881ac11b7d7d4ad1ac44885a7f3a930249a78721a05c48b` |
| Parent03935015913 | `ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3` |
| Common-pool manifest | `afc0bfe6d5b12a90b826cba6c921484d69199f14fd1ac9c5faa0d18686efaf99` |
| Registered protocol | `4a291a66a9202062757cc08dafcef35a5a3be4d5a69c7374a59ddad831d0429f` |
| Showdown source | `a78551b070769eb22e5261bb220d21153bf5788c` |
| `PS_BUILD.sha256` manifest | `0466717e87ac16896897fc79e3b1cf50a2299ed569d9b916d42d310e4051b552` |

The common archive completed at15:26:13:1303eligible files,29.30GiB, each copied,
hashed and read back before COMPLETE. Neither source pool nor live source was changed.
Separate persistent per-arm pools start from hardlinks to this archive. Existing best-policy
rotation and subsequent arm-specific snapshots remain part of the common population schedule.
The copy order's recent-four snapshot set matches the source-mtime-ranked catalog set [D]:
03927540450,03930033947,03932523346,03935015913. This is the captured population,
not proof of the exact historical live pool at parent creation.

[Captured small launch artifacts](evidence/dense-tera-launch-artifacts.json) include the full
pool/code/build manifests, config, review certificate and real-preflight outcome/audit.
Weights remain on the cluster. Shared dependency installation beyond the pinned build files
continues to rely on the existing immutable-environment rule.

## Review and launch checks [M]

Two independent Codex reviewers challenged operational and scientific assumptions. Corrections
before launch covered normal frozen-best rotation, mirrored guard detection after node changes,
exception-at-cap false completion, simulator runtime-build binding, and exact evaluation seed/
metadata auditing. New atomic process certificates distinguish RUNNING/OK/FAILED; publication
requires OK plus the matching saved counter. Frozen old training sources were not overwritten.

The earlier proposed evaluation seeds exceeded the host's24-bit limit. Before trial games,
the registered primary/smoke seeds were corrected to8263706/8263705. Training seed policy
is separately fixed in the protocol; process restarts are not bit-identical continuation.

- Repository plus dense-trial checks:397passed,38skipped,7deselected in136.77seconds.
  Three existing live-service tests were explicitly deselected; this is not universal coverage.
- Existing environment mocks:849/0; job mocks:215/0; all42old-mode argument cases identical.
- Final immutable-code preflight used the real training CLI on the A16 data host, restored
  the parent, performed41003new decisions and wrote PROCESS_STATUS=OK with finite state.
- Actual November engine then completed2duplicate pairs/4games with the smoke seed,
  passing exact seed/metadata/completeness audit. Its score is excluded from strength inference.
- Activation checked the archive/build/code/current-master hashes and exact owned trainer PID,
  installed the mode atomically and signalled only that trainer. No allocation was cancelled.

## Performance incident and interpretation [M unless marked]

First treatment updates:

| UTC | Counter | New decisions | Decisions/s | Opponent path seconds | Snapshot loads |
|---|---:|---:|---:|---:|---:|
| 17:46:20 | 3,935,057,567 | 41,654 | 50 | 813.070 | 61 |
| 17:55:35 | 3,935,099,085 | 41,518 | 73 | 504.023 | 53 |
| 18:08:25 | 3,935,140,604 | 41,519 | 54 | 666.430 | 49 |

The first update also loaded14frozen opponents; the second loaded none. No pool load failures,
uniform-fallback actions or guard trip were observed through18:04UTC. On the second update,
opponent handling accounted for about504of539collection seconds [D, rounded logged throughput].
That timer includes file loading, Net construction/transfers and inference; it is not a pure
GPU-forward timer. A live thread wait sample included `folio_wait_bit_common`, consistent with
waiting for file data. Batch memory was50,779,181,056bytes with zero OOM events.

Cold NFS reads are the leading hypothesis, not a proven exclusive cause. A separate read-only,
nice10sequential prefetch started around18:02 on the same node. The first helper attempt failed
before reading data because its inherited interactive process limit prevented `timeout` from
forking; it was relaunched with that helper's limit raised, leaving trainer limits unchanged.
Prefetch can compete for bandwidth and does not guarantee residency: the29.30GiB archive
exceeds the approximately17GB of file cache observed before prefetch. No training cache size,
population, loss, source or optimizer setting changed. Two further read-only reviewers agreed
to measure before considering a versioned storage fix; Net construction consumes Torch RNG,
so changing cache misses is not automatically an equivalent trajectory.

The historical36.2–40.7GPU-hour estimate [E] used other workloads'1434–1613decisions/s.
These startup measurements do not support that forecast. Report actual phase/hardware times
after throughput settles; do not extrapolate either startup stalls or old steady-state rates
as an established completion time. Label accuracy/loss changes are not playing-strength gains.

Update18:16UTC: a fourth update reached3,935,182,109 at91decisions/s. This remains well
below the historical forecast. The sequential warm-up was slow; it was replaced with a
read-only four-thread helper, preserving the same bytes/population/training cache capacities.
Its first launch could not start threads because Slurm reset the interactive soft process
limit to100. The relaunched Python helper explicitly raised its own limit before starting
threads; no trainer limit or training process changed. By18:15it read100files/2.4GB;
by18:17,125files/3.0GB. These include cache hits and are not a sustained NFS bandwidth
benchmark. Completion and a training-speed benefit remain unverified. The helper is capped
at7200seconds and only reads files; its code, failures, progress and subsequent training
telemetry are retained in [performance update](evidence/dense-tera-performance-update.json).

The existing check-in watches `council/*/{VERDICT.txt,FAILED}`, while the evaluator writes
nested JSON/status files. A separate `council/dense-tera-evaluation-20261206` directory now
links those two watched names to the canonical evaluation verdict/failure targets. The links
remain absent to ordinary file checks until their real targets exist; no outcome was created.
Frozen evaluator/source/manifests are unchanged. After a terminal benchmark outcome, the
orchestrator must record RELEASE for1575733 and ingest the audited result; it is not a
deployment decision. A preserved FAILED marker from an interrupted manual retry can coexist
with a later valid verdict, so inspect canonical STATUS/audit rather than erasing history.

At 19:46 UTC the read-only prefetch had finished reading all 1,303 files in 2,155.4 seconds.
DTE reached 3,937,469,477 decisions at 19:45:56 with no guard marker observed. The most
recent 20 updates had a median of 690 decisions/s and ranged from 301 to 1,155. The file
cache pass coincided with much faster collection, with substantial variation still present.
These measurements cover one warmed node and do not establish an allocation-independent ETA.

## Primary result, 2026-12-09

The control finished cooldown at 06:21 UTC. Its final counter was
4,040,078,474 and the treatment's was 4,040,066,659. Slurm job `1575733`
completed all 8,000 duplicate pairs and 16,000 games by 06:36 UTC.

The dense-Tera policy scored **50.70%** against the control at raw temperature
0.5. The paired 95% interval was **49.99% to 51.41%**. The unrounded lower
bound was 49.9877%, giving the registered decision **PARK** at this horizon.
The interval measures matchup uncertainty conditional on the trained
checkpoints from this one matched training seed. A reread of all 20 shards
reproduced the frozen audit byte for byte.
[Audit, final checkpoint hashes, and shard hashes](evidence/dense-tera-primary-20261209.json)
