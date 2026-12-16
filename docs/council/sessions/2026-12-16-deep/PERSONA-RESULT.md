# PERSONA, FPMIX and BELIEF: results (2026-12-16)

**PERSONA** (rules: `scripts/netv2_ledger/PERSONA-PREREG.md`). 1,000 seat-swapped pairs per arm against the human-trained network P3 with a 4-turn search; all complete, no errors.

| simulated opponent in our search | score | minus R55 (95%) | 97.5% (the rule) |
|---|---|---|---|
| R55: our network at 0.5 | 60.05 [58.06, 62.04] | | |
| R11: our network at 1 | 60.80 [58.80, 62.80] | +0.75 [-1.18, 2.68] | [-1.46, 2.96] |
| **MIX: half our network, half human-trained, at 1** | **62.70 [60.78, 64.62]** | **+2.65 [0.51, 4.79]** | **[0.20, 5.10]** |

MIX passes, narrowly. P3 and P4 are relatives, which favours it.

**FPMIX.** MIX against Foul Play (200k iterations), all 504 pairs, iteration counts right: 66.57 [63.71, 69.43].

| minus | points |
|---|---|
| one-turn search (the live one) | **+0.00 [-3.74, 3.74]** |
| raw network | +5.56 [1.76, 9.35] |
| D8F, on its 436 pairs (that arm has no verdict) | +0.69 [-3.44, 4.81] |

The condition for going online (pass, and at least 0 here) is met at its edge. There is no sign that MIX beats the live search against an outside opponent, so instead of a switch the two share the live battles at
random: `scripts/pkmnbot/TRIAL-PREREG.md`.

**BELIEF** (`scripts/netv2_belief/PREREG.md`). 2,473 decisions, 1,000 games, all on the pilot's path. Value of the 8-turn search's pick, points per game (first order, our network on both sides), against sets drawn as now:

| the search knows | gain |
|---|---|
| the real sets of the opponent's Pokemon already seen | **+3.63 [0.76, 6.48]** |
| all its real sets | +17.00 [13.03, 21.16] |
| (the true value of every move) | +28.95 [23.87, 34.31] |

By the rule, honest inference of the seen sets is worth building; +3.6 is its ceiling, not a forecast. Most of the value of hidden information (+13.4) lies in Pokemon that have not appeared.
