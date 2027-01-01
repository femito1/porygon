# MAIN7085 and SIXTURNS: results (each scored once by `netv2_harm/promote.sh`)

**Both RETAIN: the live bot stays as it is.** No check against Foul Play and no arena trial follows.

| | difference | against P3 | against G9P4 at 3.290B |
|---|---|---|---|
| **MAIN7085** (2026-12-31 07:41Z): main training's network at 7,095.1M, `755cfc7b6568d298`, minus SIGHT | **−0.84 [−1.95, +0.27]** | −1.40 ± 1.56 | −0.28 ± 1.58 |
| **SIXTURNS** (2026-12-31 14:00Z): six turns in 80 worlds minus eight turns in 64, both SIGHT | **+0.18 [−0.53, +0.89]** | +0.50 ± 1.00 | −0.13 ± 1.01 |

95%, two-sided; 3,000 duplicate pairs a network and opponent, 12,000 games an arm, all 750 shards. The live bot's games (62.20 and 54.20) are the same in both comparisons.

- **MAIN7085.** 300M more decisions with sight of the own Tera types did not make the searching bot stronger than SIGHT. Gains above +0.27 are outside the interval; Codex astra had expected +0.5 to +1.5 with low confidence. The network alone, without search, was not compared here.
- **SIXTURNS.** As expected at the registration, too small a difference to show. It says that the depth and the number of worlds can be traded against each other within about a point.

Files: `~/porygon-runs/promote/{MAIN7085,SIXTURNS}/VERDICT.txt`.
