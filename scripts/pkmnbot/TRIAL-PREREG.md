# TRIAL 1: one-turn search against the mixed-opponent playout search, on the arena

Written 2026-12-16, before any live game of the new search.

**Why a trial and not a switch.** MIX (64 worlds, 8 turns, mean of our critic; the simulated opponent is our network in even worlds and the human-trained P4 in odd ones, both at temperature 1) passed PERSONA:
+2.65 [0.51, 4.79] over D8F against a human-trained searching opponent (97.5%: lower bound +0.2). On Foul Play it scored 66.57 on the 504 teams, exactly what the one-turn search scored: +0.00 [-3.74, 3.74].
The registered condition for going online (pass, and an estimate of at least 0 on Foul Play) is met at its very edge. That is no evidence that it beats the search that is online.

**Arms**, chosen for each rated battle by a hash of its number, half and half: ONE = the one-turn search as online since 2026-12-15 (its position importer has had bug fixes since), DEEP = MIX.
Same network, same account, same hours, same opponents.

**Measure**: wins (tie = half), all finished battles from the start of the trial, whatever the reason of their end.
Difference DEEP - ONE, adjusted for the opponent: mean of the differences within each opponent, weighted by n1 n0 / (n1 + n0); 95% interval from the binomial variances.

**Rule**, looked at once, when 3,000 battles are finished (about two days; standard error about 1.8 points):
- lower bound above 0: DEEP plays everything. Upper bound below 0: ONE plays everything.
- otherwise: DEEP if the estimate is above 0, and said to be undecided.
Before that only a safety look: it is stopped if DEEP loses battles by the clock, by crashes or by invalid choices, or is 10 points or more behind after 600 battles.
The rating during the trial belongs to the mixture of both.

**Stopped 2026-12-19 at 1,736 of 3,000 battles**, because the user decided to put the best version online; scored once, after the decision:
DEEP - ONE within opponents +3.56 ± 4.52 points (DEEP 385 of 869, ONE 350 of 867). Not shown to be better, not shown to be worse. Almost all of it against Chimera RBP2 (64.4% against 53.6%);
against the stronger three 33.7 / 33.2, 32.1 / 31.4 and 42.3 / 43.2. This DEEP still had the importer faults that were repaired on 12-17 and 12-18.

**Since 2026-12-19 19:44:37 UTC, battle 1366192:** the repaired search plays every battle (`start-best.sh`, `best.json`; the code that scored 71.0% against Foul Play). Tested first in `test-best.sh`: 6 of 6 mock battles
through dropped connections and refused answers, and 428 recorded decisions, longest 4.7 s, no failure. Its record is counted from that battle (`since.py`).
