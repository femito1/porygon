# TRIAL 2: does searching every move help on the arena? MIX against FREE

Written 2026-12-17, before any live game of FREE and before the result of FPFREE (44 of its 1,008 games played, none looked at).

**Starts only if** FREE is admitted by `scripts/netv2_ledger/FREE-PREREG.md` (FPFREE: estimate against FPMIX at least 0, no crashed decision) and its searches cut short at 19 s stay below 2% in the replay of the 40 latest recorded arena games:
cut-short searches out of the searches attempted (`cut_short` / (`searched` + `fallbacks`)), with the settings of the trial.

**Changed 2026-12-17 20:00Z, before any live game of FREE and with FPFREE unread:** the first replay failed at the limit of 12 s: 69 of 1,178 searches (5.9%) were cut short, on an A16 that other work shared for most of the time
(1,380 decisions, 40 games; `cut_short` 69, `searched` 1,095, `fallbacks` 83). The arena gives 45 s for a decision (its rules.md), so the limit becomes 19 s for both arms, and the search as a whole 32 s before the raw network moves.
The replay is repeated with 19 s on the same games; its 2% stays. If that fails too, FREE does not play as it is.

**Replay at 19 s, 2026-12-17 ~22:30Z: PASS**, 19 of 1,178 searches cut short (1.61%; `searched` 1,145, `fallbacks` 33, `crashes` 0; 1,380 decisions, 40 games).
Seconds per decision: mean 6.21, median 6.39, 95% 12.22, longest 19.73, well inside the arena's 45. Same A16, again shared with other work (`council/freespeed-20261217/free19.txt`).
The speed condition is met; TRIAL 2 now waits only for FPFREE.

**Arms**, chosen for each rated battle by a hash of the trial's name and the battle's number, half and half:
- `mix`: the playout search that is the arm DEEP of TRIAL 1 (moves of at least 1%, plus 0.01 x log(prior)).
- `free`: the same search over every legal move; the prior counts for nothing.

The exact settings are `trial2-arms.json`; only `min_prob` and `tau` differ. `arms.py` decides the arm; the order in which the arms are written does not matter.

Both run the code of FPFREE. Same network, P4 as the simulated opponent in odd worlds, 64 worlds, 8 turns, 19 s, account, hours, opponents.

**TRIAL 1 ends when this one starts**, even if it has fewer than its 3,000 battles; it then has no verdict. Said openly: its running score is known (2026-12-17: deep 216-238, one 191-255), so dropping ONE is not a blind choice.
The reason is another one: both searches here replace ONE, and three arms would take half as long again.

**Measure**: win 1, tie half; difference within each opponent, weighted by n1 n0 / (n1 + n0), as in TRIAL 1. The battles come from the arena's public list, not from our own log, which loses a battle when our process dies.
Counted are the first 2,000 rated battles by number (the order of their start) from the trial's first battle on, whatever the reason of their end; all of them must be finished.
Before the start the old bot plays its last battle to its end; the number of the first new battle is written here. Script: `python -m scripts.pkmnbot.trial_score trial-2 mix free FIRST 2000`; it shows no score before that.

**Rule**, one look, at 2,000 finished battles (1.5 to 3 days at the 25 to 70 an hour seen so far; half-width about 4 points; on simulated battles the script's interval held the true difference in 94% of 1,500 trials):
- lower bound above 0: FREE plays everything. Upper bound below 0: MIX plays everything.
- otherwise the one with the higher estimate plays, and it is said to be undecided.

**Safety looks**, only at the script's count of losses by the reason of their end, and once, at 600 battles, at the score (the same script with N = 600):
- stop if FREE has lost more than 1% of its battles, and more than MIX, for a reason other than `normal`;
- stop if FREE is 10 points or more behind at 600.
A stop for safety means MIX plays on; it is no verdict about FREE's strength.

Reviewed by Codex before any game (audits/R59-trial2.md).
