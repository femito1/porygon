# Compact opponent snapshots play the same games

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

[Protocol](SNAPSHOT-BATTLE-PARITY-PREREG.md) · [Evidence](evidence/snapshot-battle-parity)
