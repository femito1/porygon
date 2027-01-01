# TRIAL 4: the first challenger that passes, against the live bot, on the arena

Written 2026-12-30, before any score of MAIN7085 or SIXTURNS was opened. Codex astra asked for a randomised trial of 3,000 battles that is ready at once (DECISION-8.md, sixth answer).

**Starts only if** a challenger has won its match (`netv2_main7085/PREREG.md`, SIXTURNS.md), passed the check against Foul Play (`netv2_harm/PREREG.md`), and the trial's own program with both players has gone through the stand-in arena without a fault (24 battles, five at once, dropped connections, refused answers, killed workers).

**Arms**, chosen for each rated battle by a hash of "trial-4" and the battle's number, half and half (`arms.py`): `live` = the bot online now (SIGHT, 8 turns, 64 worlds); and either `main` = the network of MAIN7085 with the live search, or `six` = SIGHT with 6 turns and 80 worlds. The two searches come from `netv2_harm/arms.py`, the table of the check. One program, the live bot's own, for both arms, on one card, with the same workers. Which challenger it is, is written below at the start; if both have passed, it is MAIN7085, and SIXTURNS waits.

**Size:** the first 3,000 rated battles by number from the trial's first battle on, about 20 hours at 152 an hour. As in TRIAL 3, the standard error of the difference is about 1.75 points: this decides which one plays on, it is no proof of a small gain.

**Measure and rule**, one look at 3,000 finished battles, as in TRIAL 3: the difference within each opponent, `python -m scripts.pkmnbot.trial_score trial-4 live main FIRST 3000` (or `six`). The one with the higher estimate plays on. "Better on the arena" is said only if the 95% interval leaves out 0; otherwise it is called undecided, whichever plays.

**Safety looks**, daily, only at losses for another reason than a normal end: stop, and the live bot plays alone, if the challenger has lost more than 1% of its battles that way and more than `live`. No look at the score on the way.

**A move to another machine** during the trial changes both arms at the same moment: `start.sh` goes on with the trial wherever it is started.

**Started:** not yet.

**2027-01-01: not started.** Neither challenger qualified: MAIN7085 and SIXTURNS both ended with RETAIN on 2026-12-31 (`../netv2_main7085/RESULT.md`). The live bot stays as it is, and no battle of this trial was played.
