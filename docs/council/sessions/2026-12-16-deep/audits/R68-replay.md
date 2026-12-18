# R68: Codex on the replay of FREE against MIX: launcher, audit, scorer, design (2026-12-18). My check of each claim

Answer: `~/.cache/porygon-cx/R68-out.md` (Codex CLI, read-only, ephemeral). Verdict: **FIX FIRST**. No replay game has been played.

| Codex's claim | My check | Holds? | Done |
|---|---|---|---|
| 1a: the launcher takes a wrong seed, order or number of games, and an inherited `N` or `PIKANODE` changes the run | read | yes | the jobs are a table inside the script and again in the scorer; inherited settings are unset |
| 1b: the registration does not cover what runs outside the folder (Showdown, Foul Play, its wrapper, the shared shell code) | read | yes | `fp_replay_register.sh` writes the hashes of 3,826 files: code, networks, both Showdown builds, Foul Play with its wrapper and engine, node, poke-env, the shared shell code. They are checked before and after the games |
| 1c: a failed arm does not stop the job | read: `play()` returned the status of its own message | yes | it stops the job, with exit 1 |
| 1d: a client can wait for its login for ever | read in `vs_foulplay.py` | yes | an arm in which no game has finished for an hour is stopped and fails |
| 1e: a row that cannot be written (disk full) is lost silently | his probe; not repeated | plausible | the arm ends with `fp_audit.py --complete`, which fails on any missing row |
| 1f: two launches at once can share a folder | read | yes | the folder is made exclusively |
| 1g: the server of the arm before may still hold the port, and jobs 800 apart share one | read | yes | the arm waits up to 5 minutes for a free port, else fails |
| 1h: at the time limit an arm is cut off and its folder blocks a second try | read | yes | 3 days are asked for explicitly; a failed job is moved aside and played again whole |
| 2: a make-up round can only replace a battle that was never created, not one that broke off, and it counts running battles as missing | read in the server patch: pairs are numbered as battles are created | yes | the server's list of created battles is counted; a round waits until the running ones have ended, and a battle that never ends fails the arm |
| 3a: the audit accepts 504 server rows with one client row, a changed lead, and an idle client that a later round hides | reproduced in `tests/test_fp_audit.py` | yes | registered counts, ordered teams, one record of ours for each of the server's, first-round clients by name |
| 3b: the check of Foul Play's iteration lines refuses a clean mix and accepts a log that is nearly empty | read | yes | exact: two lines for each position searched. All ~18,000 stored decisions have them |
| 3c: the pilot is a smoke test only | his sums are right | yes | said so in FREE-PREREG.md |
| 3d: `killed` counts a decision before `decisions` does, 2.04% instead of 2% | read | yes, too small to matter | nothing |
| 3e: the scorer takes the same job twice, and prints one job's gain before it finds the other unfit | reproduced | yes | both registered jobs are audited first, and their teams must differ; only then anything is printed |
| 4: "at most 30 s a decision" is wrong: six more rounds can follow, and the watchdog waits up to 91 s | read: the watchdog is `min(2 * share + 10, left - 6)`; the share of a full clock is 40.5 s (the 30 s hold inside the search only), so 91 s, and only for a search that hangs | yes | no new round later than 10 s after the target; the text says what happens. Searches that never started are counted apart (`skipped`) |
| 5: a Light Clay that was knocked off still lengthens later screens | found by both of us | yes | already repaired (R67, "Checks after the repairs") |
| 6: FREE passes half the time if the two are equal; a drift of a whole job is outside the interval; the speed test of FREE is older than the repairs | agreed | yes | said so in FREE-PREREG.md; each job's own difference is reported |

Tests: `test_fp_audit.py`, `test_extplayer_lock.py`, `test_deep_cut.py`: 34 passed.

**Still open:** a trial of the new launcher (`smoke`: 24 + 26 games per arm on teams that no job uses), and Codex's look at these repairs (R69). The clock check has passed (R67).
