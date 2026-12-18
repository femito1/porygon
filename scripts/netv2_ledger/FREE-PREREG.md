# FREE: does our search trust our own network too much?

Written 2026-12-16, before any game of these arms. The user's question: should the search be stripped of its assumptions? PERSONA removed one (the opponent plays like us) and gained. This tests the mirror image,
the assumption about ourselves. The search never looks at a move to which our network gives less than 1%, and it adds 0.01 x log(prior) to the value of the others. A move that the network wrongly
dismisses can therefore never be played, however good the playouts would show it to be.

**Arms**, all the search MIX of PERSONA (64 worlds, 8 turns, half human simulated opponent) against the same opponent (P3 with its 4-turn search), same 1,000 seat-swapped pairs (seeds 8268600 + shard):
- MIX: the finished arm of PERSONA, not played again.
- WIDE: every legal move is searched; the term 0.01 x log(prior) stays (a move at 0.01% starts 0.09 behind a certain one).
- FREE: every legal move is searched and the prior counts for nothing. The playouts alone choose.

The opponent is the same in all three arms: its own search keeps its 1% and its 0.01 (audits/R48-ceiling-free.md found that it did not, before any game).

Both cost two to three times as much time per decision as MIX. The risk is known: more candidates with the same 64 worlds means that a lucky bad move is chosen more often.

**Rule**, on paired differences to MIX with 97.5% intervals (two arms), at least 98% of the pairs in all arms and no errors. First line that applies:
1. An arm has its lower bound above 0: PASS (the better one, if both). It then plays Foul Play (504 pairs, as FPMIX), and goes to the arena only if its estimate there against MIX is at least 0 and its
   slowest decisions fit the arena's 45 s clock.
2. The upper bounds of both arms are below +1: the pruning is harmless, keep MIX, closed.
3. Otherwise OPEN, keep MIX.
Separately, for the question "strip everything": if FREE minus WIDE has its 95% upper bound below 0, the network's prior is worth keeping.
Also reported, without a rule: how often a move below 1% is chosen.

**Amended 2026-12-16 18:30Z, before any finished shard:** both arms together would take about 35 hours. WIDE is dropped (its few started shards are ignored); FREE alone is compared with MIX, with a 95% interval in
place of 97.5%. The rule is otherwise unchanged. "FREE minus WIDE" falls away, so a failure of FREE will not say whether the pruning or the missing prior was at fault.

## Follow-up FPFREE, written 2026-12-17 after FREE passed and before any of its games

FREE against Foul Play: the teams (seed 8274960, 504 pairs), network, client, code and 200,000 iterations of FPMIX; only `min_prob` 0 and `tau` 0 differ. One repair in `deepplayer.py`: log(prior) is floored at 1e-12, as
in `deep.py` (a prior that underflows to 0 gave 0 x log 0 = not a number, which can win the `max`). It changes nothing in MIX, whose moves all have at least 1%.
- The rule above holds: on to the arena if the paired estimate FREE minus FPMIX is at least 0, at least 98% of the pairs are complete, Foul Play's iterations are right, and no decision crashed.
- Said beforehand: the interval will be about +-3.7, so an estimate at or above 0 does not show a gain against Foul Play; it only admits FREE to a randomised live trial, which decides. If the upper bound is below 0, FREE is closed
  for play against outsiders.
- Speed: FREE needs about twice the time of MIX per decision. Online it keeps the limit of 12 s; the share of decisions cut short there must be below 2% in a test before it plays.

## FPFREE result: NOT FIT (2026-12-18 05:10Z), and the rerun FPFREE2, written before any of its games

FPFREE played all 1,008 games, but `fp_audit.py` against FPMIX says NOT FIT: 375 crashed decisions of ours (FPMIX: 0). A crashed decision plays a random move. For the record only, not a verdict:
63.49%, FREE minus FPMIX -3.08 [-7.17, +1.02] over 504 pairs.

Cause, from the logs. `HonestPlayer.choose_move` runs `decide` in a thread with no lock, and each player has one Node host pipe. A decision still running when its battle ends overlapped the next battle's first decision on the same pipe.
- The crashes come in pairs, at the same moment and from the same player: the old battle gets a reply split at 4,096 x n + 4 characters (73,732, 385,028, 516,100), and the new battle an empty one.
- About 55 games have one such crash. One player (c2x0) also lost its host for good (BrokenPipe; the step log records one out-of-memory kill, and a crashed decision never told the host to forget its battle). That gave 324 crashes in 19 games, and all 15 games with five or more crashes were lost.
- FREE decides about twice as slowly as MIX, which is why only FREE met the race.

FPFREE2 is FPFREE again. Same teams (seed 8274960, 504 pairs), network 363404a1, P4, Foul Play 200,000 iterations, settings and code, with two repairs only:
- `extplayer.py`: one lock per player around `decide`. Test: `tests/test_extplayer_lock.py` fails without it (4 overlapping decisions).
- `deepplayer.py`: the host forgets the battle even when a decision crashes.

Neither changes a decision that does not crash, so FPMIX (0 crashes) stays the comparison. It runs in its own allocation (training partition, T4, 24 cores instead of 30). Foul Play's iterations are fixed, so fewer cores only make it slower.

The rule is unchanged: `fp_audit.py` must say FIT (no crashed decision), then on to the arena if FREE2 minus FPMIX is at least 0. If the upper bound is below 0, FREE is closed for outsiders. The first run is not pooled with it. If FPFREE2 is again not fit, FREE is not admitted and there is no third run.
