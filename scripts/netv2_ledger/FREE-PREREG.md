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

## Correction to the cause above (2026-12-18, before any FPFREE2 game)

The paragraph "Cause, from the logs" is incomplete, and FPFREE2 must not start as registered there. Overlapping decisions on one pipe explain the crash messages, but not why decisions were still running when their battles ended.
- 26 of our games were lost on the clock and one was given up. FPMIX has none. All 26 are in pairs with a crash. I had written that the delays stayed well inside the timer; that was wrong.
- The 26 games took 205 to 309 s longer than the usual pace for their number of turns. That is consistent with a few very long decisions; no timed-out request was identified.
- Cramorant is in 12 of the 26 games (15.5 times its usual rate) and Minior-Indigo in 3 (19 times). `rust/pikanode` refused every position with either of them, so those playouts ran in Showdown, about six times slower per choice.
  This is consistent with slow playouts as the cause, and no more: about 11 of the 26 games have neither Pokemon, and their cause is not known.
- `seconds: 300` was no safeguard: a challenge battle has at most 300 s on its clock.
- One way for the overlap to start (Codex R65, shown with a probe of poke-env that I have read but not rerun): after the battle is over, a late "[Invalid choice]" makes poke-env ask for another decision in the old room.
- Why the host of c2x0 was lost is not established either; the memory kill in the step log is only near it.

Repairs (each claim of Codex and my check: `docs/council/sessions/2026-12-16-deep/audits/R65-fpfree2.md`):
- Clock: the client reads the time left that the server sends, and gives each decision a share that a battle of any length can afford. At the limit the playouts are scored as far as they came.
- Reliability: the network's own choice is ready before the search; a host that hangs or fails is replaced; a battle that is over is neither searched nor answered.
- The loader takes temporary formes. The importer rebuilds temporary and permanent formes and the Slow Start count.
- `fp_audit.py` refuses damaged or incomplete records, games lost on the clock, and more than 2% of decisions cut short, killed or without a clock reading.

Checks: `formes_check.js` before the repairs had 183 of 1,058 active formes and 93 of 164 Slow Start counts wrong. My first claim "after, none" held for the active Pokemon only. The wider check now has 57 of 164,845 comparisons wrong,
all the word "shiny" on Morpeko. `validate.js`: 3,153 positions, 3,133 identical to Showdown to the end, 20 refused, none different.

**FPFREE2 as registered above is withdrawn before any game.** The repairs change decisions, so FPMIX is no longer its comparison. Both MIX and FREE must be played again with the repaired code on the same teams.
That design is to be registered below before any of its games, after the timing, a reliability pilot and Codex's second look.

## FREE against MIX, replayed with the repaired code (design written 2026-12-18 ~17:55Z, corrected after Codex R68 ~18:30Z, R69 ~18:50Z and R70 ~20:30Z, before any of its games)

**Question.** Against Foul Play, does the search over every legal move (FREE: `min_prob` 0, `tau` 0) do better than the same search with the 1% cut and the prior's small bonus (MIX: 0.01, 0.01)?

**Both arms are played again.** The repairs change decisions (audits R65 to R68), so no earlier run is a comparison, and none is pooled with this one.

**Design.** Two jobs, `fp_replay_run.sh DIR one` and `fp_replay_run.sh DIR two`, each in an allocation of its own (1 GPU, 24 cores, 3 days). Each plays both arms, one after the other on the same machine and the same teams: 504 games per arm, that is 252 pairs with the teams swapped.
- Job `one`: seed 8274960, FREE first. Job `two`: seed 8274970, MIX first. Seeds, order and number of games are fixed in the script and again in the scorer; they cannot be given from outside.
- Network 363404a1, P4 in every odd world, 64 worlds x 8 turns, temperature 0.5, 12 Foul Play instances at 200,000 iterations.
- Two seeds, because two fresh servers with one seed would play the same pairs (R67, 6b).
- What is paired: the teams, and the number with which Showdown starts a battle's dice. The games part as soon as the players choose differently, and the dice of our search depend on the order in which battles start, so in effect only the teams are paired.

**Time.** The same rule for both arms. The search aims at a share of the clock, and never at more than 30 s. It can take longer than that: after the target it plays on until every world has one scored turn (at most six rounds, none started later than 10 s after the target), and a search that hangs is killed only
when twice its share of the clock and 10 s are over (91 s at a full clock), or 6 s before the clock runs out, or, with 12 s or less left, when half of that is over. FREE compares more moves and so needs more time. Its speed was measured before the repairs (TRIAL2-PREREG.md), not since; how often either arm is cut short, and how often too few worlds were left so that the network's own move was played, is reported beside the result.
The search looks at the clock only between steps: short of that kill, which can fall in the middle of a step, a step that has begun is finished. So the time a machine needs per step is part of what is compared, and it weighs more on FREE, which plays more moves per step (with a fake clock, 64 of 64 worlds were kept at 7 s a step and 31 at 11 s, where the network's own move is played).

**Pilot.** Each job first plays 24 games per arm on teams of its own (its seed + 1). They are read for reliability only: the audit must find both arms fit, or the job stops there. This is a smoke test: 24 games without a fault still allow one in about 12% of games (one-sided 95%, games taken as independent; 6% for the 48 of both jobs). Their results are not counted.

**Fit to be scored.** `fp_audit.py`, each arm against the other arm of its job. In short: exactly the registered pairs, each played twice with the teams swapped, the same ordered teams in both arms, one record of ours for each of the server's and in agreement with it, no crashed decision, at most 2% of our decisions
killed or skipped, at most 2% without a clock reading, Foul Play's iteration count in its log for every position it searched, and for each side at most 1% of the games (at least one) decided off the board; a game both left idle counts for both. Decisions cut short are part of the player: reported, not judged.
An arm that is not complete stops its job. If any arm of either job is not fit, nothing is scored and no result is printed. A job that failed for a reason outside the player (node, queue) is moved aside and played again whole, on the same seed; a job that failed through the player is not.

**Score.** `fp_replay.py RUNS SHA256`, with the hash of `REGISTRATION.sha256` that was committed before the jobs were submitted: the mean over the 504 pairs of FREE's minus MIX's score, with its 95% interval. One look, when both jobs have ended with `COMPLETE`. No script prints a result before that. The clients' own logs hold each game's result, as they must; nobody opens them before the score.

**Decision.**
- At least 0: FREE is admitted to the arena (TRIAL2-PREREG.md), where it is judged on its own.
- Upper bound below 0: FREE is closed for outside opponents.
- Otherwise: MIX stays, and FREE is not admitted.

**What it can show.** With 504 pairs the interval is about 4 points to each side, so only a large difference shows. If the two are equal, FREE passes about half the time: admission means that the estimate did not fall below 0; the interval may still allow harm. The interval counts pairs as independent. A drift that lasts a whole job is not in it;
the opposite order in the second job cancels a change that both jobs share, not one that strikes a single job: 10 points lost in the second half of job `one` alone would look like +5 for FREE. Each job's own difference is therefore reported too. The level of either arm against Foul Play is reported beside it.

**What the registration covers.** `REGISTRATION.sha256`: our code and networks, both Showdown builds with their packages, Foul Play with its wrapper and engine, node, Python, poke-env. The job makes the list again before and after the games and compares the two, so a change to a file on the list, or a file more or fewer, stops it. The scorer takes only two jobs whose lists, before and after, have the one committed hash. It starts from an empty
environment. Not covered: the operating system, the graphics driver, and the remaining Python packages (torch by its version only). Cores and graphics card are written in the job's `STATUS`; other people's work on the same machine is not controlled.

**Registered 2026-12-18 ~21:25Z, before any game that counts.** Code of commit 7fa12e97 in `council/fpreplay4-20261218`; hash of `REGISTRATION.sha256`:
`d0792289deada1d050dcbd98ac4413a28319754db0b4a7fd34ab86e6f233348f`. The trial run of the launcher (`smoke`, teams that no job uses) ended COMPLETE at 21:19Z with the list unchanged and both arms fit: 24 + 26 games per arm, FREE cut short in 0.79% and 0.58% of its decisions, MIX in none. Its results were not looked at and are not counted.
Job `one` runs in allocation 1584257 (24 cores; about 10.4 h expected from the trial, 12.7 h left), job `two` in one of its own. If the allocation ends first, job `one` has failed for a reason outside the player and is played again whole, as said above.
