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

## TRIAL 4 with DEDUCE (added 2027-01-01, before the first game of its match with the option)

No battle of this trial has been played, so its name, size (the first 3,000 rated battles), measure, rule and safety looks stay as they are above. It starts only if DEDUCE wins its match (ADVANCE) and passes the check against Foul Play.

**Arms:** `live` = the bot online now; `deduce` = the same network and turns, the sets of the seen opposing Pokemon drawn by what the battle has shown, with the number of worlds measured for the match. Scored with `python -m scripts.pkmnbot.trial_score trial-4 live deduce FIRST 3000`.

**Program:** the live bot's, with the search of the match laid over it (`deep.py`, `deepplayer.py`, `host.js`, `worlds.js`, `netv2_deduce/evidence.js`); both arms run in it. The live arm has to play as before: on 40 recorded requests the old and the new program must give the same choice and the same numbers. It takes the live program's place while no bot runs, and goes back if no battle of the trial comes within half an hour.
