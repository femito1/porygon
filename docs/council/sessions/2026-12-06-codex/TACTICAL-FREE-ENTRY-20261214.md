# Directional switch rule after an early low-HP request

The frozen ridge rule gained **+0.04 percentage points** over keeping
the active Pokémon in the primary panel, with a 95% interval of
**−0.44 to +0.52**. It gained **0.00 points** against the older checkpoint.
The primary upper bound lies just above the registered +0.50 point
threshold. The verdict is **unresolved**. Neither holdout justifies
adoption.

| Rule | Primary at 3.935B | Shift at 1.355B |
|---|---:|---:|
| Ridge | +0.04 [−0.44, +0.52], 32 switches | 0.00 [−0.38, +0.38], 20 switches |
| Mechanics | +0.10 [−0.10, +0.30], 4 switches | +0.12 [−0.05, +0.29], 4 switches |
| Switch at every eligible root | −0.49 [−1.57, +0.59], 187 switches | −0.85 [−2.08, +0.37], 157 switches |
| Random roots matched to ridge coverage | −0.08 expected | −0.11 expected |

Scores are percentage-point differences in terminal score across
all 640 primary or 512 shift originals. The fit used 152 eligible
roots from 512 training originals and was published before scoring
either holdout. There were 2,432 training, 2,992 primary and 2,512
shift continuations. The primary and shift had 16 and six corrected
trapped choices respectively. The audit retains all continuations
under the registered handling rule. An independent count reproduced
the ridge estimates and matched the fitted weights to the published
training-only artifact.

The shadow pass over 48 earlier Foul Play games found four decisions
where the ridge rule would have intervened. All games in that pass used
the reference policy, so it supplies a coverage estimate. The strength
estimates above concern an intervention against two frozen G9q policies.

[Protocol](../../../../scripts/netv2_early_turn/TACTICAL-FREE-ENTRY-PREREG.md)
· [Evidence](evidence/tactical-free-entry/)
