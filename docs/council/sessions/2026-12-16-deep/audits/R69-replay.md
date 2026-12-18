# R69: Codex on the repairs of R68 (commit b03b3264), and my check of each claim

2026-12-18. Codex's verdict: FIX FIRST. No registered game had been played. Every claim was checked against the code before anything was changed; the probes marked "test" are now in `tests/test_fp_audit.py`.

| # | Claim | My check | Done |
|---|---|---|---|
| 1a | The scorer takes other settings: it looked for pieces of text, so `"worlds": 640` passed for 64, and generation, opponents and network were not looked at | Right | The settings line of every arm must match the registered one word for word. Compared with a real manifest: it fits. 7 altered settings are refused (test) |
| 1b | It scores without the job's `COMPLETE` | Right | The last line of both jobs' `STATUS` must be `COMPLETE`, which the launcher writes after pilots, games, file comparison and audit (test) |
| 1c | 251 of 252 team pairs could be shared between the jobs | Right as code; cannot happen with two seeds | One shared pair is refused (test) |
| 1d | A winner who sat in neither seat was credited to us; swapped roles passed | Right. The server cannot write it, but the check costs a line | Winner must be one of the two players, our client ours, Foul Play theirs (test) |
| 1e | Teams were compared without nature and EVs | Right | Every field of every set (test). On the 1,008 real games of FPFREE the swap still holds |
| 1f | Battle files are read again after the audit | Right, harmless | The score uses what was audited |
| 2 | Results come out early: the arm script printed the clients' win rates and wrote `result.txt`, for pilots too | Right, and it broke the "one look" of the design | Removed. Codex also wants access to the raw logs restricted: not done, I run the jobs and could lift any lock. The design says that nobody opens them |
| 3a | An iteration fault found in the last minute, or a stall, did not fail the arm, and the next arm would play | Right | Both stop the arm, before each round and at the end |
| 3b | `sha256sum --check` accepts malformed lines and does not see added files | Right | The list is made again and compared |
| 4a | If another job holds the port, our clean-up kills that job's Foul Play | Right: job numbers 800 apart share a port | Processes are found by our own job's names. The port test has a time limit |
| 4b | The stall watch can fire between rounds, find nobody and leave; a full disk ends it before it stops anyone | Right | It keeps watching, stops first and writes second |
| 4c | One hour without a finished game can be legitimate (32 minutes away, then a 29-minute game) | Only with a single opponent left, but possible | 90 minutes |
| 5 | Created and finished battles were counted, not matched | Right | Matched by room (test). At the end: exactly the registered number created, none unfinished |
| 6a | Half the iterations in 1000 ms states, or double in 500 ms states, passed | Right | The count must be that of the decision's own time (test). Foul Play's kept log of FPFREE passes: 3,028 decisions |
| 6b | A decision cut off by a restart was dropped unread | Right | Its counts are checked, not their number (test) |
| 6c | Only one of twelve logs is kept | Right | All are kept, compressed |
| 6d | An old "Waiting for a" can pass for a dead instance's readiness | Right, harmless: the instance restarts and the client waits for it | Nothing |
| 7 | Our own time limit without a message of the server's was charged to Foul Play; a game both left idle only to us | Right | Ours is ours; both idle counts for both (test) |
| 8 | Decisions that never started were in the numerator and not in the denominator. My "nothing" on this in R68 was wrong | Right, I was wrong | They are in both (test). Counted in the audit; the player is unchanged |
| 9 | The registration misses node packages, Python, `gloria/src`, torch's libraries, the card, and settings taken from the caller | Right. Outside the player's own folder no link hides a file | The first three are in the list. Torch's libraries are not (5 GB on a slow disk): said in the design. The launcher starts from an empty environment and writes down cores and card |
| 10 | Timing: 64 worlds kept at 7 s a step, 31 at 11 s, which means the network's own move; a step can begin before the limit and end long after | Right, and it is the player as it would play | Said in the design. The share of decisions with too few worlds is now printed |
| 11 | "Only the teams are paired" is inexact; a fault in one job's second half looks like an effect | Right | Text corrected |
| 12 | The git index held an older launcher | Right | Committed from the working tree |

No change touches the player (`extplayer.py`, `deepplayer.py`, `deep.py`), so the clock check (R67) still stands.
