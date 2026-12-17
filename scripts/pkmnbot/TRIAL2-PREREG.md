# TRIAL 2: does searching every move help on the arena? MIX against FREE

Written 2026-12-17, before any live game of FREE and before the result of FPFREE (44 of its 1,008 games played, none looked at).

**Starts only if** FREE is admitted by `scripts/netv2_ledger/FREE-PREREG.md` (FPFREE: estimate against FPMIX at least 0, no crashed decision) and its searches cut short at 12 s stay below 2% in the replay of the 40 latest recorded arena games:
cut-short searches out of the searches attempted (`cut_short` / (`searched` + `fallbacks`)), with the settings of the trial.

**Arms**, chosen for each rated battle by a hash of the trial's name and the battle's number, half and half:
- `mix`: the playout search that is the arm DEEP of TRIAL 1 (moves of at least 1%, plus 0.01 x log(prior)).
- `free`: the same search over every legal move; the prior counts for nothing.

The exact settings are `trial2-arms.json`; only `min_prob` and `tau` differ. `arms.py` decides the arm; the order in which the arms are written does not matter.

Both run the code of FPFREE. Same network, P4 as the simulated opponent in odd worlds, 64 worlds, 8 turns, 12 s, account, hours, opponents.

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
