# BLIND: does our network have real blind spots?

Written 2026-12-17, changed after Codex's review (audits/R60-blind.md), before any run. FREE (search every legal move, ignore the network's prior) beat MIX by 4.75 points, and 26% of its picks are moves to which the network gives less than 1%.
A pick is the highest of up to 13 noisy means, so a part of its lead is luck. If the rest is real, the network dismisses good moves, and training should be made to try them.

**Data**: 1,000 of our recorded arena games (random), up to 3 random decisions each, replayed as they stood; every attempt is written down. Real positions against real outside opponents, for measurement only; nothing is trained on them.

**Measure**: the playouts of FREE (64 worlds, 8 turns) run twice with independent worlds and dice. The first run chooses, the second judges: the value of FREE's pick minus the value of what MIX plays there
(its pick from the first run; where only one move passes 1% MIX does not search, and the network's own mixture counts). "Blind" = FREE's pick has a prior below 1%.
On blind picks a third, independent run plays FREE's pick and MIX's move to the end of the battle (64 worlds): real results, no critic.

**Rule** (95% intervals over games, blind picks only, in hundredths of a win):
- second run's upper bound below +1: BELOW TARGET, no training on blind spots.
- second run's lower bound above +1 and the lower bound to the end above 0: REAL. Then a training fork is designed (Codex first).
- second run's lower bound above +1 but the upper bound to the end below 0: CRITIC, the gain is an error of our critic.
- otherwise OPEN. No verdict if more than 10% of the positions fail.

Reported without a rule: by kind of move (switch, move, Tera), by whether MIX would have searched, and the picks that are not blind.

**What it cannot show**: the same network also plays on inside all runs, in worlds built by the same importer. A bias that they share looks real. Only games decide that (FPFREE, TRIAL 2, and the fork's own match).
