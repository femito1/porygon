# Where arena games slip away (2026-12-19, exploratory: no rule was fixed beforehand)

Raw network's value V along 3,224 recorded arena games (bots' games before the swap of 12-19) against a control of 2,793 games of the raw network with a copy of itself (`mirror.py`). Numbers: points of winning chance a game that V promised and the game did not bring.

| | arena | copy of ourselves | difference |
|---|---|---|---|
| whole game | 10.9 | 5.0 | 5.9 |
| decisions while the opponent still holds its Tera | 6.9 | 3.6 | 3.4 |
| decisions after it is spent | 4.0 | 1.5 | 2.5 |
| turns 1 to 8 | 2.7 | 2.5 | 0.2 |
| turn 9 on | 8.2 | 2.6 | 5.6 |
| the turns in which the opponent uses Tera (chosen by what came after, so only descriptive) | 4.1 | 0.7 | 3.3 |

- About half of the loss is V's own optimism: it also appears against a copy.
- The rest comes after turn 8. The clearest single event is the opponent's Tera: -4.5 points each in the arena, -0.9 against a copy (z -8.7).
- Not a cause yet: better opponents gain in many places, and arena games were partly played by the search while V is the raw network's.
- The 2,000 games against P4 say little here: P4 is so much weaker that V errs the other way everywhere (+33 points).
