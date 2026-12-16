# DEEP: looking several turns ahead with the full network on both sides (2026-12-16)

640 seat-swapped pairs per arm against the raw network (cooled 4.960B), all complete, no errors. Same teams in every arm.

| arm | against the raw network | minus BASE |
|---|---|---|
| BASE: one-turn search, 16 worlds (online until now) | 56.25 [53.74, 58.76] | |
| D1: opponent played by the full network from its own view, 64 worlds, 1 turn | 61.09 [58.60, 63.59] | +4.84 [1.80, 7.89] |
| D4: 4 turns | 65.78 [63.44, 68.13] | +9.53 [6.49, 12.58] |
| D4R: 4 turns, replacements searched too | 66.33 [63.94, 68.72] | +10.08 [6.96, 13.20] |
| D8: 8 turns, mean of the critic | 66.56 [64.15, 68.97] | +10.31 [7.39, 13.23] |

D8 was picked by the registered rule. This is a screen: the winner's own number is slightly too high, and in these games the opponent is the same network that the search uses to
predict it. The confirmation (1,000 new pairs) and Foul Play on the teams of the earlier arms are running; rules in `scripts/netv2_ledger/DEEP-PREREG.md`.
