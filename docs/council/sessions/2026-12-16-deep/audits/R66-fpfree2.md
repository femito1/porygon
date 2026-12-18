# R66: Codex's second attack on the FPFREE2 repairs (2026-12-18). My check of each claim

Answer: `~/.cache/porygon-cx/R66-out.md` (Codex CLI, read-only, ephemeral). Verdict: **FIX FIRST**. Still no FPFREE2 game played.

| Codex's claim | My check | Holds? | Done |
|---|---|---|---|
| 1a: the client reads the clock only after it has chosen: poke-env holds a battle's messages back while it decides, and `Time left` comes in its own message after the request | read in `ps_client.py` and `room-battle.ts`; a test with a fake server that obeys the same lock fails on the old client | **yes. My repair of R65 did nothing in a real game**, and my "deadline test" could not see it, because it did not go through a server | `extplayer.py` listens before poke-env's lock: requests, clock readings and results are noted when they arrive |
| 1b: a corrected request (trapped switch) comes without a new reading | `room-battle.ts`: `if (!request.update) this.timer.nextRequest(player)` | yes | the same clock runs on |
| 1c: a queued `win` leaves `battle.finished` false | same lock | yes | the result is noted on arrival too |
| 1d: a host restart can outlive its watchdog | read | yes | the decision gives up if the watchdog has |
| 1e: a stall in the GPU keeps the lock although Node is killed | read | yes | accepted: that player's decisions fall back to the network's own move, and the audit counts them |
| 2: in a search that is cut off, moves are compared over unequal numbers of turns, and the last value is carried on | reproduced in `tests/test_deep_cut.py` | yes. It is not neutral: a line falls behind just when somebody faints, and its last value is from before that | `deep.py`: each world counts only the turns that all its candidates have reached. A world in which some candidate has no scored turn is still left out for all of them; `why` now counts these |
| 3: the importer loses Rage Fist's hit counter | a check of the whole battle state against the real one | yes | repaired, and the same check found much more (below) |
| 4: the audit passes a tie by "All players are inactive" and stops at a challenge that was not accepted | read; both now in `tests/test_fp_audit.py` | yes | an idle tie counts as our loss on the clock; `no_accept` rows are reported and left out |
| 5a: both games of a pair have the challenger in the first seat | read in the patch and `ladders.ts` | yes | the same for both arms: noted, not changed |
| 5b: the launcher says 300 s | it is the old `fpfree_run.sh`; `fpfree2_run.sh` says 30 | no | nothing |
| 5c: the 2% limit on decisions cut short can refuse a clean run | yes: under this clock rule a cut is part of the player | yes | the share is printed, not judged. Killed decisions and missing clock readings stay faults above 2% |
| 5d: enforce all 504 pairs; equal load for both arms | yes | yes | to be settled in the registration |
| 5e: no failure in 48 games still allows about 6% | 1 - 0.05^(1/48) = 6.05% | yes | the pilot will be read as that |

## What the check of the whole state found

`state_check.js` plays games in Showdown and compares every field of the rebuilt battle with the real one. `importer.js` and `worlds.js` had, among others:
- Rage Fist's hits and Last Respects' fainted Pokemon counted from zero.
- The lock of Outrage and the like, two-turn moves and Truant were lost.
- Screens of the opponent always lasted 5 turns, also for a setter with Light Clay (8).
- Pressure was never counted. **This one was mine**, from the first repair: a second `case '-ability'` was never reached.
- A partial trap lost its source when the battle was copied, and a trap did not end when its setter left.

Apart from Pressure these are older than FPFREE2. They affect every earlier run of the honest search, and the live bot still has them.

Left as they are (rare, or without effect on a choice): the toxic stage of Gliscor, stat changes on turn 1, Petal Dance ending silently, some `last move failed`, the health of a substitute that was hit, counters of abilities on the bench, what a disguised Zoroark did.

Last run with the code of this commit (2026-12-18 17:36Z): `formes_check.js` 164,788 right and 57 wrong, as before, all the word "shiny"; `state_check.js` on 4 x 40 games: only the kinds just listed.

## The fast simulator

The loader (`rust/pikanode`) now takes locked moves, two-turn moves and Truant. `validate.js` on games rich in traps and locks: every position that it took ended the same as in Showdown; only transformed or disguised Pokemon were refused.
It needs about 130 microseconds a choice, Showdown about 750.

## Still open

The clock against a real server (since passed, see R67); timing; the design with equal load; registration; the reliability pilot; R67 on this round.
