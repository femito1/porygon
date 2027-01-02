# From a won match to the arena: the check for harm against Foul Play, for MAIN7085 and SIXTURNS

Written 2026-12-30, before any score of either match was opened. Codex astra's decisions: `docs/council/astra-20261227/DECISION-7.md` (the check comes before netv2_moves) and DECISION-8.md, sixth answer (promotion at once and without gaps; each player with its own search).

**What was wrong until today.** `run.sh` gave both players one search, the live one, and `score.py` asked for exactly that search twice. A new *network* was compared rightly (SIGHT on 2026-12-25: both searches were meant to be the same). SIXTURNS changes only the search: SIGHT would have played as itself in both arms, the check would have ended near 0 and said "on to the arena trial". Found by Codex astra by reading; no such run was ever made.

**The two players** (`arms.py`, one table for the runner, the scorer, the trial and the tests):

| check | live player | new player |
|---|---|---|
| MAIN7085 | SIGHT `7969697382c42b9d`, 8 turns, 64 worlds | the challenger's network, 8 turns, 64 worlds |
| SIXTURNS | SIGHT, 8 turns, 64 worlds | SIGHT, 6 turns (six weights of 1/6), 80 worlds |

Both searches are written to files (`live.json`, `new.json`) before the first game and belong to the registered files. The scorer reads from the record of each run what was really played, compares each arm with its own line of the table, and gives no score if one differs, if the network does not belong to the check, or if the two players are the same one. `tests/test_harm.py` holds the old mistake: two eight-turn searches in SIXTURNS are rejected.

**Everything else as on 2026-12-25** (`netv2_sight/SEARCH-PREREG.md`, "Added 2026-12-24"): 24 pilot games an arm, read for faults only; two parts of 504 games an arm (252 pairs of teams each), the second in the other order; Foul Play with 200,000 iterations; the same teams for both arms. The search and network code is that of the matches (`main7085/code2`). Seeds: MAIN7085 8303000 (pilot 8303001, second part 8303010), SIXTURNS 8304000 (8304001, 8304010). Rehearsal: 8305000 and up, no result read.

**Rule.** One score. New minus live at least −2.5 points: **on to the arena trial** (`pkmnbot/TRIAL4-PREREG.md`). Below: stop, SIGHT stays.

**Who does it.** `promote.sh`, called by `follow.sh` on the machine with 24 cores as soon as the last game of a match is there and before anything that follows it: the match's registered score, once; after ADVANCE this check; after a pass the test of the trial's program. Every end is written to `promote/STATUS`. Games against Foul Play that were broken off are not played again without a person. MAIN7085 goes first. If both pass, the second waits for the end of the first trial, and the two changes are not combined without a test of the combination.

**Rehearsed 2026-12-30, 18:08Z to 18:50Z** on dove02, both checks from "ADVANCE" to "READY" with the real programs, on seeds of their own (8306000, 8305000; for MAIN7085 the network of the cooldown's rehearsal). Only the 24 pilot games an arm were played; the scorer was not run and no win rate was read. All four arms were fit, "as registered" by the new check of the manifests, and the two arms of SIXTURNS were played with different searches (8 turns and 64 worlds against 6 turns and 80 worlds). The trial's program passed for both challengers: 24 battles, five at once, 22 and 20 workers killed, 9 and 8 dropped connections, no answer late or wrong. The waiter for TRIAL 4 has been running since 23:02Z.

## DEDUCE (added 2027-01-01, before the first game of its match with the option)

If DEDUCE's match ends with ADVANCE (`../netv2_deduce/MATCH-PREREG.md`), the same check with the same rule (new minus live at least -2.5 points, one score).

| check | live player | new player |
|---|---|---|
| DEDUCE | SIGHT, 8 turns, 64 worlds | SIGHT, 8 turns, the sets drawn by what the battle has shown, the number of worlds measured for the match (`DEDUCE_WORLDS`) |

Seeds: 8309000 (pilot 8309001, second part 8309010), used nowhere before; rehearsal 8310000. Both players run in the match's program, in which the live player's search is unchanged, with the one repaired file `evidence.js` (MATCH-PREREG.md, changes). `promote.sh DEDUCE` stops if a file is not the match's or not the checked one, if the number of worlds was not measured, or if the two players are the same. `promote.sbatch` starts it when the match's job ends.

Changed 2027-01-02, while the match was still being played and no score of it was open (`docs/council/astra-20261227/DECISION-11.md`, section 3; no threshold or seed is touched): the registered comparison of the live player in the live bot's program and in the trial's (40 recorded requests, the same choice and the same numbers) is now done by `promote.sh` itself before it writes `READY`, and its proof names the program by checksum (`PARITY`). Until now only the rehearsal had done it. `trial.sh` refuses DEDUCE without its program or without that proof.
