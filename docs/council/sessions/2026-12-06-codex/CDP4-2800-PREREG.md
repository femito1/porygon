# Does P4 reach G9q's strength with far fewer decisions?

Uncooled, G9P4 at 2.800B decisions scored 48.83% and G9q at 4.920B scored
49.27% against the same reference on the same teams. The lines share their
recipe. P4 started from a network trained on higher-rated human games, and
its opponent pool holds about 270 recent snapshots where G9q's holds about
1,700. Matching strength at 57% of the decisions would change which line
deserves the faster GPU.

## Branch

Cool the checkpoint at 2,800,024,455 decisions (SHA-256
`8dc320978278734ab9bc1ee98fbfec95660c7e5abbb29b9c1498683f1981ffa7`) with the
recipe in [CD4955-PREREG.md](CD4955-PREREG.md): P4's recorded live arguments,
a 5M cosine cooldown to one tenth of the rate, entropy floor 0.35, the same
hardware settings, and P4's own pool up to the branch point. It runs on the
data host's A16 after the G9q branch. The main P4 run does not stop.

## Panels

Raw policies at temperature 0.5, 2,048 mirrored pairs each, no early looks.

| Panel | Candidate | Opponent | Seed |
|---|---|---|---:|
| 1. Lines | Cooled P4 2.805B | Cooled G9q 4.960B | 8264932 |
| 2. Reference | Cooled P4 2.805B | Cooled G9q 2.035B | 8264930 |

Panel 2 reuses the teams of the G9q branch's promotion panel.

- **P4 is stronger** if panel 1's lower bound exceeds 50%.
- **P4 matches G9q within two points at 57% of the decisions** if panel 1's
  lower bound exceeds 48%.
- **P4 is behind** if panel 1's upper bound is below 50%.
- P4 earns external tests if panel 2's lower bound exceeds 50%.

If the G9q branch fails, panel 1 is not played. This compares two single
training runs, so it cannot separate the effect of the starting data from
the effect of the pool. Seed 8264932 was unused on 2026-12-14.

## Clarification, 2026-12-14 21:25 UTC, before the cooldown or any game

After an outside review. The readings overlapped: an interval between 48% and
50% is both "within two points" and "behind". Both can be true, and both will
then be reported. About ±1.4 points is the expected precision.

"Matches G9q at 57% of the decisions" is a statement about these two
checkpoints. P4 also differs in starting data, human-policy anchor and pool,
so the result cannot show which of them caused a difference.

Panel 1 needs only G9q's finished cooled network, not G9q's panels. Each
panel stands alone, as in CD4955. The driver was restarted before its
cooldown began, to add checks for a stale upstream status, a partly used
pool and a changed network file.
