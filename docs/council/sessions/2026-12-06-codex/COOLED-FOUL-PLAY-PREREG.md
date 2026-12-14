# Foul Play test for newly cooled networks

Network against network gains have often not carried over to Foul Play.
This test decides whether a newly cooled branch replaces cooled G9q 2.035B
as the deployment network. It was written before either branch had played a
panel game.

## Who plays

- Cooled G9q 4.960B, if the lower bound of its promotion panel exceeds 50%
  ([CD4955-PREREG.md](CD4955-PREREG.md)).
- Cooled P4 2.805B, if the lower bound of its reference panel exceeds 50%
  ([CDP4-2800-PREREG.md](CDP4-2800-PREREG.md)).

If neither qualifies, nothing is played. If both do, G9q plays first and
both use the same seed.

## Match

1,008 games in 504 mirrored pairs for each network, raw policy at
temperature 0.5, against Gen 9 Foul Play at a fixed 200,000 iterations per
nominal second. Same launcher, iteration check and server as the earlier
60.8% (2.035B) and 61.3% (3.920B) matches. Seed 8274960, unused in the
repository on 2026-12-14. Six Foul Play instances run at once on the data
host instead of 20, because only eight CPUs are available. Foul Play's
search is limited by iterations, not time, so this does not weaken it.

Report the paired 95% interval over complete pairs. An iteration mismatch
or fewer than 480 complete pairs voids the match. A start-up failure with no
games is replayed once with the same seed.

## Decision

- **Beats Foul Play** if the lower bound exceeds 50%.
- **Becomes the deployment network** if the lower bound exceeds 55.8%, five
  points under the reference's 60.8%. At the expected half-width of 2.9
  points, that needs about 58.7%.
- If both pass, deploy the winner of the P4 against G9q panel when its
  interval excludes 50%, otherwise G9q.
- Differences between networks' Foul Play scores are descriptive. Two
  matches of this size cannot resolve less than about four points.

The PSBot match for a promoted network needs its own protocol.
