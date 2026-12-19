# R78 · Final check of the K study and CAUSE

Codex read the page `scripts/netv2_rare/RARE-LABELS.md` against both plans and rebuilt the top-tenth contrast from the raw rows (4,343 positions). I checked each point myself.

| Finding | Resolution |
|---|---|
| Test A meets its registered FORESIGHT rule; the page did not say so. | Correct. The page now gives two causes that hold, with two cures. |
| "The search promised +14.1, the moves bring +1.0" compares q(a) - v with a - b. | Correct. Against our own network a - v is +8.62, b - v +7.66, a - b +0.95. The page shows all three. The registered line itself (a - b) is unchanged. |
| The +0.35 of three opponents together against -0.07 of our network alone uses three times the worlds. | Correct. At 8 worlds each, mixing still beats our network alone against an opponent not used: +0.19 [0.07, 0.31] on G9s, +0.18 [0.07, 0.28] on P4. Exploratory, same rows (`equal.py`). |
| K: say "no equal-cost advantage detected", not "K is not the problem". | Adopted. K stays OPEN. |
| The positions are selected by a search against S; strength and style of P4 and G9s are confounded. | Stated as limits. |
| Routing of opponents, seeds and dice; the contrast where the network gives b at least 95%. | Sound; contrast +0.72, -3.43, -4.05. |

Advice taken: before any training with mixed opponents, test mixing inside the search at equal worlds, on new games, against an opponent none of the arms uses.
