# Compact opponent snapshots pass the battle parity test

Storing historical opponents' weights as FP16 changed the focal score by
**0.00 points (−0.51 to +0.51)** over 384 mirrored pairs. The registered limit
was ±1 point, so the method advances to a timing check.

| Snapshot | Score change | Winners changed, of 256 games | Games identical in winner, length and rejections |
|---|---:|---:|---:|
| 1.138B | −0.78 | 2 | 252 |
| 2.838B | +0.78 | 2 | 248 |
| 4.513B | 0.00 | 0 | 253 |

Files shrink from 24.1 MB to 12.5 MB. Keeping the newest 128 snapshots in
full and compacting the rest would free about 17 GiB of the G9q job's
96 GiB, which stood at 94.4 GiB at 19:28 UTC. The job has been killed for
memory four times since December 6.

## Timing check, registered before it runs

Load 64 snapshots spread evenly over the pool, at least 128 behind the
newest, from node-local memory with the production loader (`src-24c633f`).
Time the original and the compact file in alternating order after one
untimed load of each kind. Every restored weight must be float32, every
buffer must be equal, and every weight must equal the rounded original. The
method passes if the median compact load takes at most 10% longer.

### Result

**Pass.** Compact files loaded in a median 52.2 ms against 55.4 ms for the
originals (median paired ratio 0.94). All weight and buffer checks held for
the 64 snapshots. [Timings](evidence/snapshot-load-time/RESULT.json)

## Deployed to G9q, 2026-12-14 20:15 to 20:19 UTC

The 1,579 oldest of 1,707 snapshots in G9q's live pool were converted in
place. The tool is `scripts/compact_snapshot_pool.py`. This freed 18.4 GB.
The job's process memory plus files held in memory fell from 89.5 to 70.0 GB,
with a limit of 103 GB. The trainer kept running. Every original is kept, and all 1,579 compact
files were later checked to hold exactly the FP16 rounding of their original
weights, with buffers and metadata unchanged ([check](evidence/snapshot-battle-parity/COMPACT-VERIFY.json)). The originals are in
`council/resume-20261214/compact/g9q-originals` on shared storage. The next
G9q job starts from the compact pool. Snapshots saved after this date are
full size, so the tool needs to run again every few weeks.

[Protocol](SNAPSHOT-BATTLE-PARITY-PREREG.md) · [Evidence](evidence/snapshot-battle-parity)
