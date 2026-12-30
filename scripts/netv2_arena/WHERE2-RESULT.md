# The late-game shortfall is gone (2026-12-30)

`WHERE2.md`, computed once, 04:12Z. 4,603 arena games of the current bot since 28 December (4,605 less two draws or games without decisions of ours) against 4,000 games of its raw network with a copy of itself. Points of winning chance a game that the network's value promised and the game did not bring:

| | arena | copy of itself | difference (95%) |
|---|---|---|---|
| whole game | +3.19 | +4.01 | -0.82 [-2.92, +1.27] |
| turns 1 to 8 | +0.46 | +1.83 | -1.36 [-2.27, -0.46] |
| turn 9 on | +2.73 | +2.19 | **+0.54 [-1.32, +2.41]** |

**By the rule: GONE.** From turn 9 on the difference is 0.5 points and not certain to be above 0; the rule asked for 2 points and a lower end above 0. December's 5.6 points came from an older bot: a network that did not see its own Tera types, partly without search. No training from varied starting positions is prepared on this ground.

**What it says.** Against the arena's opponents the network's value is now about as right as against a copy of itself, early and late. The games we lose there are mostly lost as the network expects them to be, not thrown away late in positions it takes for won. The gap to the leaders is therefore not one place in the game that can be repaired.

**What it does not say.** That we play the late game well: the measure compares the value with the result, and a player who plays badly and knows it has no shortfall. Nor that varied starting positions would not help; only this reason for them is gone. Two things changed since December (the network, and the search in all games), so their shares are unknown.
