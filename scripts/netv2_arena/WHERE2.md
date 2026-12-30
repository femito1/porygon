# Where arena games slip away, repeated with the current bot

Written 2026-12-30 03:40Z, before any number of it was computed. Codex astra's order (docs/council/astra-20261227/DECISION-6.md, section 3): a training comparison with more varied starting positions is prepared only if the late-game shortfall of `WHERE-RESULT.md` (19 December, exploratory, an older network) shows again.

- **Arena:** all recorded games of the bot since 2026-12-28 16:57Z (SIGHT, `7969697382c42b9d`, with the live search), about 4,600, finished before this was written; `values.py`.
- **Control:** 4,000 games of the same raw network against a copy of itself, `mirror.py`, seed 8463000.
- **Measure:** V is the raw network's winning chance at each of our decisions. A game's shortfall is the sum of V now minus V at the next decision (at the end: minus the result). It is split at the turn of the decision: turns 1 to 8, turn 9 on. Draws are left out, as before. Difference arena minus control in points a game, 95% interval over games (`late.py`).
- **Rule:** the late shortfall **PERSISTS** if the difference from turn 9 on has its lower end above 0 and is at least 2 points. Otherwise **GONE**, and no training from varied starting positions is prepared on this ground. December's numbers: 5.6 points from turn 9 on, 0.2 before.

Only aggregates are used; no opponent is modelled or looked at alone. The known limits of December stay: better opponents gain in many places, and in the arena the search plays while V is the raw network's, so this locates a loss and does not explain it.
