# R76: Codex reviews AGAIN before its first result, 2026-12-18

AGAIN (`scripts/netv2_again/`) asks: in our playouts the raw network takes over after the first move, but the real bot searches again every turn. Does that change which move is best now?
Codex read the code and the draft registration and tried to break them. Each claim was checked here before anything was changed.

| Codex's claim | My check | Done |
|---|---|---|
| The arms are paired at the follow-up; if one arm has a forced switch, later dice are no longer shared (noise, not bias) | right: the draw was keyed by a step counter | dice keyed by turn, seat and count within the turn |
| A battle that ends with `terminal: false` was scored as a tie; `deep.py` throws such worlds out | right | thrown out, and counted |
| Up to 8 of 16 worlds could be lost and the position still count; the loss may depend on the move | right | every lost world recorded; a position fails above 4 of 32; no verdict above 2% of all worlds |
| The list of games used by BLIND is missing from the repository | right, it was only on the cluster | committed |
| The follow-up search sees only what we would have seen | agreed | |
| Eight turns of rain from a Damp Rock would be lost in the importer | the code path exists but cannot be reached: 0 such rocks in 120,000 generated sets, and 0 of 232 weather spells in 481 arena games ran past the normal length | no change |
| An order stopped by full paralysis is not known to the rebuilt view | right and small: our own order is missing from our own log | accepted as it is |
| Add the network's favourite move as a third arm: is it the search, or only the missing temperature? | good: it separates "searches again" from "plays its best move" and costs at most one more battle | built |
| +0.27 is a conversion from one simulated match, not a law; the ratio could lie between +0.14 and +0.72. A DROP does not show the assumption is harmless | right | registration reworded |
| The bootstrap held the shrink factors fixed; the error of the covariance must be clustered by game | right | factors refitted in every draw, everything clustered by game |
| About 1,250 positions, one per game, for 80% power at a true +0.50 | plausible | see the registration |
| Test a small, timed version of the follow-up search at once | not now: the full version is the upper gate. If that shows nothing, a smaller one will not either | GO pays for the timed version first, then for a match |

**Two errors of my own found on the way.** (1) Copies of copies of a simulated battle lost the players' names, so every follow-up failed in the first trial (fixed with a test, 06b5563).
(2) Using the measured correction as it is would lose about 0.7 hundredths a decision through noise alone, so the first scorer would have buried a small real effect. The correction is now shrunk by the part that repeats between two independent sets of worlds.

**The scorer on invented data** (600 positions, 30 repeats; hundredths of a win):

| true spread of the correction | gain, shrunk | gain, as measured | best possible |
|---:|---:|---:|---:|
| 0 | 0.00 | -0.33 | 0.20 |
| 1 | +0.02 | -0.21 | 0.29 |
| 2 | +0.22 | +0.11 | 0.58 |
| 4 | +1.16 | +1.14 | 1.54 |

The interval's width agrees with the spread over repeats, or is somewhat wider (0.136 against 0.096 at 4).
With a true spread of 2 the gain found is +0.22 where +0.58 is possible, so a real but small effect can end as DROP or OPEN. That is a limit of the number of worlds, not of the idea.
