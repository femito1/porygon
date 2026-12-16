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

## Confirmation: ADOPT

1,000 new seat-swapped pairs per arm (seeds 8268100+), all complete. D8F = D8 on the Rust simulator (same numbers as Showdown).

| arm | against the raw network | minus BASE |
|---|---|---|
| BASE | 57.90 [55.93, 59.87] | |
| **D8F** | **64.85 [62.92, 66.78]** | **+6.95 [4.57, 9.33]** |

The registered rule (lower bound above 0) is met. The gain is smaller than the +10.31 of the screen, as expected for a picked winner; **+6.95 is the number to quote**.
BASE logged 64 fork errors, all from one position of one game (a Future Sight volatile that the engine refuses): at most 0.05 points.
Still the same limit: the opponent is the network that the search uses to predict it. The bot goes online with it only if Foul Play does not contradict it.

## Foul Play (FPDEEP): no verdict, and no sign of the gain

D8F as an online client against Foul Play at 200k iterations, on the teams of the earlier arms. Three Foul Play instances stopped answering (cause not established; their logs were not kept), so 873 of 1,008
games and 436 of 504 pairs were played: below the registered minimum of 480, **no verdict**. All iteration counts were right. On those 436 pairs:

| | points |
|---|---|
| D8F | 64.79 [61.75, 67.84] |
| minus the one-turn search | **-1.15 [-4.92, 2.63]** |
| minus the raw network | +3.56 [-0.46, 7.57] |

So +6.95 against our own network goes with about nothing against an opponent that shares nothing with us. The interval excludes a gain of more than 2.6 over the one-turn search. The likely reason is
measured in `scripts/netv2_ledger/PERSONA-PREREG.md`: the search plans against a copy of our network, and neither the arena nor a human-trained network plays like it. D8F does not go online.
