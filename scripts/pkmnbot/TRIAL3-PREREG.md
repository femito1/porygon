# TRIAL 3: does the network that sees its own Tera types win more on the arena? SIGHT against LIVE

DRAFT, 2026-12-25, before the check for harm against Foul Play is read (none of its scores looked at). Final only with the commit that takes this line out, before the first battle.

**Starts only if** the check for harm (`scripts/netv2_sight/SEARCH-PREREG.md`, "Added 2026-12-24") says ON TO THE ARENA TRIAL, and both arms pass `test-trial3.sh` (the mock arena with refused answers and dropped connections, forced search failures in each arm, recorded games).

**Arms**, chosen for each rated battle by a hash of the trial's name and the battle's number, half and half (`arms.py`): `live` = the network online now (363404a17d7a2527); `sight` = SIGHT cooled (7969697382c42b9d). One program and the same search settings (`best.json`) for both, on one card. The simulated opponent in even worlds is the arm's own network, as in the test that SIGHT passed.

**What has to be decided** is which of the two plays on, not whether a paper can claim a gain. A battle's result has a standard deviation of 0.48 at a win rate of 36%, so the difference between two halves of N battles has a standard error of 96/√N points:

| N | days at 850 a day | standard error | right choice if the true difference is 1.5 | if it is 0.75 |
|---|---|---|---|---|
| 3,000 | 3.5 | 1.75 | 80% | 67% |
| 6,000 | 7 | 1.24 | 89% | 73% |
| 12,000 | 14 | 0.88 | 96% | 80% |
| 33,000 | 39 | 0.53 | 99.8% | 92% |

A proof (80% power at two-sided 5%) of +1.5 needs about 33,000 battles, 39 days. By then TWIN and SIZE will have brought other candidates. A wrong choice between two bots that differ by 0.75 points costs 0.75 points.

**Size:** the first 6,000 rated battles by number from the trial's first battle on, about 7 days. **Measure:** as in TRIAL 2 (the arena's public list; win 1, tie half; difference within each opponent, weighted by n1 n0 / (n1 + n0)). Script: `python -m scripts.pkmnbot.trial_score trial-3 live sight FIRST 6000`.

**Rule**, one look at 6,000 finished battles:
- the one with the higher estimate plays on. The gain found offline (+1.48 ± 0.58) does not move this threshold: if half of it carries over, give or take 2 points, the best threshold would be −0.28 instead of 0, worth 0.005 points (Codex);
- "better on the arena" is said only if the 95% interval leaves out 0; otherwise it is called undecided, whichever plays.

**Safety looks**, daily, only at losses for another reason than a normal end: stop, and LIVE plays, if SIGHT has lost more than 1% of its battles that way and more than LIVE. One look at the first 2,000 battles, only for harm: `trial_score ... 2000 --harm` says "STOP" (upper end of the 95% interval below 0, that is about 4.2 points behind) or "go on", and no number. It stops 2.5% of equal challengers, 29% of those 3 points worse and 64% of those 5 worse. A stop is a decision for safety and no verdict about the strength.

**If another candidate (TWIN, SIZE) is ready before the end,** it waits for the end; the next trial then has the winner of this one as its first arm. (Three arms at once: 12.6 instead of 14.1 days for both, and about the same chance of ending with the best bot, 68% against 65 to 77%.)

**Reviewed by Codex (@Enji)** on 2026-12-25; it first proposed 33,000 battles and agrees with 6,000 for this decision.
