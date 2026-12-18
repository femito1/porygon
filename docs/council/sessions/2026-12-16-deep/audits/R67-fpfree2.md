# R67: Codex's third attack, on the repairs after R66 (2026-12-18). My check of each claim

Answer: `~/.cache/porygon-cx/R67-out.md` (Codex CLI, read-only, ephemeral). Verdict: **FIX FIRST**. No replay game has been played.

| Codex's claim | My check | Holds? | Done |
|---|---|---|---|
| 1a: after a corrected request, the client waits at least one more second, although the clock may have less | read; a test with 0.2 s left waited 1 s | yes | no minimum wait any more; below 12 s the client waits for at most half of what is left |
| 1b: after a reconnection the client can use the wrong clock and answer twice | read | only for a client that reconnects. Ours does not, and the server runs on the same machine | nothing for the replay. The live bot has its own connection code |
| 1c: a timer that is turned on after the first request is missed by the decision in progress | read: Foul Play sends `/timer on` when its own loop starts | yes, but it only shortens the first search | our client also turns the timer on, as the battle opens |
| 2a: a game that stops at the host's limit of 2,000 rounds counts as a draw | read in `host.js` | yes in the code; a search of 8 turns cannot get there | such a world is dropped for all candidates |
| 2b: worlds in which some candidate has no scored turn yet are left out when the time is over, and they are not a random part | his probe, now a test in `tests/test_deep_cut.py` | yes | the cut waits until every world has one scored turn, for at most six rounds |
| 3: Court Change moves the screens but not who set them, so a Light Clay screen ends 3 turns early | read in `importer.js` | yes | the setter moves with the screen, and is looked up on its own side |
| 4: Rust counts the fainted Pokemon again, so one that was revived is missing (Supreme Overlord) | read in `lib.rs` | yes | the position carries the count |
| 4b: the target of Meteor Beam is 0 and not 1 | he found no effect in singles | no effect known | nothing |
| 5a: the audit accepts 503 pairs if the reference also has 503, teams that never swap, and games all won on Foul Play's clock | reproduced in `tests/test_fp_audit.py` | yes | the pairs must be 0 to N/2 - 1, swapped, with the teams of the reference; at most 1% of the games may end off the board, for each side |
| 5b: the audit refuses a clean run because of the clients of a make-up round | reproduced | yes | only the first round's clients are counted |
| 5c: a make-up round can play more games than are missing | read in `fp9_deep.sbatch` | yes | it plays exactly the missing number |
| 6: one job per arm mixes the machine with the arm; both arms at once disturb each other | agreed | yes | two jobs. Each plays both arms one after the other on its own teams, in opposite order |
| 6b: two fresh servers with one seed play the same pairs | known | yes | two seeds, so the server needs no change. `fp_replay.py` pools the pairs |

## Checks after the repairs (cluster, 17:50-17:53Z, folder `pikapro-formes/r67`)

- **Rebuilt battle against the real one** (`state_check.js`), on three sets of games: any, with revived or counted faints, with screens. The number of fainted Pokemon is right in all 8,393 worlds.
  In the screens set, wrong side conditions fell from 17 to 16 of 3,996 worlds (own side 12 to 11, opponent's side 5 to 5). The Court Change repair is therefore right but tiny. The other 16 had one cause of their own (mine, not in Codex's list): the code remembered that a Pokemon had *once* shown a Light Clay, not whether it still held one
  when the screen went up, so a screen set after a Knock Off lasted three turns too long. Now what the setter held at that moment is kept (17:58Z, folder `r68`): 0 wrong of 3,996 on the same games, and on 80 new ones 0 of 4,641 (before: 29).
- **Rust against Showdown, played to the end with the same dice** (`validate.js`): 2,752 games could be played in both (1,045 any, 648 screens, 585 and 474 faints), and all 2,752 were identical. 19 more were left to Showdown by the loader (type change, transformed).
- **Tests:** `test_fp_audit.py`, `test_deep_cut.py`, `test_extplayer_lock.py`: 19 passed.

**The clock check against a real server passed** (2026-12-18 18:29Z, `clock_check.py`, folder `council/clock-20261218/run2`): 24 whole games with the timer on, 1,867 decisions, every one with the server's reading, no game lost on the clock.
Players that spend all they may and 1.3 s more kept at least 52 s; with every fifth decision hanging until its host was killed, at least 18 s; with random switches, at least 12 s. The server refused 245 of those switches, as meant (235 to a fainted Pokemon, 10 by a trapped one).
A second try after a refusal counts from the original request, so its "wait for the clock" of up to 32 s is the first try's thinking time. It was run with the client of commit 1e7037ed, before the changes of this round and of R68. Those change what happens with 12 s or less on the clock, and no decision here had less than 16 s: that part is covered by `test_extplayer_lock.py` only.

Codex's look at this round is R68 (`R68-replay.md`).
