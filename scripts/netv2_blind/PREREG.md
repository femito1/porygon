# BLIND: does our network have real blind spots?

Written 2026-12-17, before any run. FREE (search every legal move, ignore the network's prior) beat MIX by 4.75 points, and 26% of its picks are moves to which the network gives less than 1%.
A pick is the highest of up to 13 noisy means, so a part of its lead is luck. If the rest is real, the network dismisses good moves, and training should be made to try them.

**Data**: 600 of our recorded arena games (random), 3 random decisions each, replayed as they stood. Real positions against real outside opponents, used for measurement only; nothing is trained on them.
**Measure**: the playouts of FREE (64 worlds, 8 turns) run twice with independent worlds and dice. The first run chooses, the second judges: the value of FREE's pick minus the value of the move MIX would pick from the first run.
On picks with a prior below 1% ("blind") this is the size of the blind spots without the luck of the choice.

**Rule** (95% interval over games, blind picks only):
- lower bound above +1 hundredth of a win: REAL. Then a training fork is designed that starts self-play from such positions, so that the network itself learns what these moves are worth (review by Codex first).
- upper bound below +1: LUCK. No training on blind spots; FREE's gain has another source.
- otherwise OPEN.
Reported without a rule: by kind of move (switch, move, Tera) and by whether MIX would have searched.

**What it cannot show**: both runs use the same network to play on and to judge. A bias that they share looks real here. Only games decide that (FPFREE, TRIAL 2, and the fork's own match).
