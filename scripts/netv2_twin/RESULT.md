# TWIN: result (scored once, 2026-12-27 17:52Z)

**NOT WORTH IT.** Giving the simulated opponent a network that sees its own Tera types does not make the live search stronger. By the rule the idea is dropped: no check for harm, no arena trial.

## Numbers (12,000 duplicate pairs an arm, all 2,250 shards, both sides searching)
| | all | against P3 (human-trained) | against G (G9P4 at 3.290B) |
|---|---|---|---|
| live | 56.08 ± 0.58 | 60.57 | 51.58 |
| twin | 56.06 ± 0.58 | 60.57 | 51.55 |
| **twin − live** | **−0.02 [−0.62, +0.58]** | +0.00 ± 0.83 | −0.03 ± 0.86 |

95% intervals, each opponent with weight one half. The rule (PREREG.md) dropped the idea if the upper end is below +1: it is +0.58. Reported without a rule: on the old seeds −0.27 ± 0.86, on the new ones +0.24 ± 0.84.

## How to read it
- **Where SIGHT's gain comes from** (no rule, 6,000 pairs that both play): sight − twin = +1.76 ± 1.10. The simulated opponent is the same in both arms there, so what SIGHT gains is gained by our own player, which sees its Tera types in its proposals and values. No gain is seen from what the simulated opponent knows about its own team.
- It is one more change of the simulated opponent that shows no gain (third opponent and lessons: OPEN; without the human-trained half: worse). The next gains are more likely in our own player than in the opponent model.
- Limits: one network as the twin, two opponents of our own making, no arena games.

## Repairs before the score
Shards played twice and four files with 2 to 8 stray bytes after a whole file: PREREG.md, notes of 12-25 and 12-27. All 2,250 files were read whole before the one scoring.
