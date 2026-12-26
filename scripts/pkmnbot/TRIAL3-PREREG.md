# TRIAL 3: does the network that sees its own Tera types win more on the arena? SIGHT against LIVE

Final, 2026-12-25, before the first battle. Written before the check for harm was read; that check then said ON TO THE ARENA TRIAL (SIGHT - LIVE +0.00 ± 3.83 against Foul Play, 504 pairs). **Changed after that and before the first battle:** 3,000 battles instead of 6,000, and no harm look at 2,000 (see Size). The reason is that the author of the project found seven days too long, not the result of the check.

**Starts only if** the check for harm (`scripts/netv2_sight/SEARCH-PREREG.md`, "Added 2026-12-24") says ON TO THE ARENA TRIAL, and both arms pass `test-trial3.sh` (the mock arena with refused answers and dropped connections, forced search failures in each arm, recorded games).

**Arms**, chosen for each rated battle by a hash of the trial's name and the battle's number, half and half (`arms.py`): `live` = the network online now (363404a17d7a2527); `sight` = SIGHT cooled (7969697382c42b9d). One program and the same search settings (`best.json`) for both, on one card. The simulated opponent in even worlds is the arm's own network, as in the test that SIGHT passed.

**What has to be decided** is which of the two plays on, not whether a paper can claim a gain. A battle's result has a standard deviation of 0.48 at a win rate of 36%, so the difference between two halves of N battles has a standard error of 96/√N points:

| N | days at 1,300 a day | standard error | right choice if the true difference is 1.5 | if it is 0.75 |
|---|---|---|---|---|
| 3,000 | 2.3 | 1.75 | 80% | 67% |
| 6,000 | 4.6 | 1.24 | 89% | 73% |
| 12,000 | 9 | 0.88 | 96% | 80% |
| 33,000 | 25 | 0.53 | 99.8% | 92% |

A proof (80% power at two-sided 5%) of +1.5 needs about 33,000 battles, 25 days. By then TWIN and SIZE will have brought other candidates. A wrong choice between two bots that differ by 0.75 points costs 0.75 points.

**Size:** the first 3,000 rated battles by number from the trial's first battle on, about 2.3 days at the rate of the last 24 hours (about 1,300 a day; the 850 of the draft was older). Why not 6,000: if the true difference is drawn from 0.74 ± 2 (half of the offline gain carries over, give or take 2 points), choosing after 3,000 battles loses 0.19 points of win rate on average against always knowing the better one, after 6,000 it loses 0.12. The 0.08 points between them are not worth two more days in which the next candidate waits. **Measure:** as in TRIAL 2 (the arena's public list; win 1, tie half; difference within each opponent, weighted by n1 n0 / (n1 + n0)). Script: `python -m scripts.pkmnbot.trial_score trial-3 live sight FIRST 3000`.

**Rule**, one look at 3,000 finished battles:
- the one with the higher estimate plays on. The gain found offline (+1.48 ± 0.58) does not move this threshold: if half of it carries over, give or take 2 points, the best threshold would be −0.57 instead of 0, worth 0.01 points (at 6,000 battles −0.28 and 0.005, Codex);
- "better on the arena" is said only if the 95% interval leaves out 0; otherwise it is called undecided, whichever plays.

**Safety looks**, daily, only at losses for another reason than a normal end: stop, and LIVE plays, if SIGHT has lost more than 1% of its battles that way and more than LIVE. There is no look at the score on the way: at 1,000 battles it could only see a loss of 6 points or more, and the trial is over a day and a half later.

**If another candidate (TWIN, SIZE) is ready before the end,** it waits for the end; the next trial then has the winner of this one as its first arm. (Codex compared three arms at once with one trial after the other, at 6,000 battles a trial: about the same chance of ending with the best bot, 68% against 65 to 77%.)

**Reviewed by Codex (@Enji)** on 2026-12-25; it first proposed 33,000 battles and agreed with 6,000 for this decision. The change to 3,000 came later and was not reviewed by it.

**Started** 2026-12-25 16:15:48Z on gpuvm35 (job 1592037); FIRST = battle 1568103. Both networks checked at the start (363404a17d7a2527 blind, 7969697382c42b9d sighted).

**Moved on 2026-12-26.** Job 1592037 ended at 08:24Z, 85 minutes before its limit; the bot finished its battle and left cleanly after 961 battles. Its successor was still queued, so the bot was offline until 15:12:22Z, when it went on in job 1597565 on parrot (one NVIDIA A16; before: gpuvm35). Same networks (checked at the start), same search, same rule for the arms, so both arms change machine at the same moment. No score read.
