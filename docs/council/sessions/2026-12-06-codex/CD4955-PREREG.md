# Cool the current G9q and measure what the last billion decisions added

The uncooled 4.920B snapshot scored 49.27% against the cooled 2.035B
reference. That mixes training progress with the cooldown. This test
compares cooled networks only.

## Branch

Start from the G9q checkpoint at 4,955,029,900 decisions (SHA-256
`167b6fba474ef964d7d1b3a4031089f8ae6654cfd9e73316ecd0259a76da2dec`).
Use the recipe of the 3.920B branch: the live trainer's recorded
arguments, a 5M-decision cosine cooldown from learning rate 7e-5 to
7e-6, and an entropy floor of 0.35. The opponent pool holds the same
snapshots up to the branch point and the same frozen opponents.

It runs on the data host's A16, so the main run does not stop. These
settings differ from the earlier branches, for hardware only: 6 simulator
workers instead of 28, opponent cache of 40 networks on the GPU, and no
evaluation games during the branch (evaluation never changes the weights).
The branch is void if it ends before its 5M decisions or trips a guard.

## Comparison

Raw policies at temperature 0.5, in-process Gen 9 simulator at revision
`7b02eb3`, 2,048 mirrored pairs (4,096 games) per panel, fixed in advance
with no early looks. Report the ordinary 95% interval over pair means.

| Panel | Candidate | Opponent | Seed |
|---|---|---|---:|
| 1. Promotion | Cooled 4.960B | Cooled 2.035B, the deployment reference | 8264930 |
| 2. Progress | Cooled 4.960B | Cooled 3.920B, the previous branch | 8264931 |

- **Promote to external tests** against Foul Play at 200k iterations and
  PSBot's released app if panel 1's lower bound exceeds 50%.
- **G9q is still improving** if panel 2's lower bound exceeds 50%.
- **G9q's progress has slowed below two points per billion decisions** if
  panel 2's upper bound is under 52%.
- Otherwise the panel is inconclusive at this size.

The deployment network changes only after an external test. Network against
network gains have often not carried over to Foul Play here: 3.920B beat
2.035B by 53.18% directly, then scored 61.34% against Foul Play next to
60.8% for 2.035B.

Seeds 8264930 and 8264931 were unused in the repository on 2026-12-14.

[Uncooled screen](CURRENT-CHECKPOINT-SCREEN-RESULT.md)

## Clarification, 2026-12-14 21:25 UTC, before any panel game

After an outside review. The rules above do not change.

- The results describe one cooled checkpoint. The cooldown has no fixed
  seed, as in the earlier branches.
- The 52% rule means that cooled 4.960B beats cooled 3.920B by less than two
  points. One matchup does not measure a learning rate across training.
- Each panel stands alone. It counts only if all 2,048 pairs pass the audit,
  even if a later stage of the lane fails.
