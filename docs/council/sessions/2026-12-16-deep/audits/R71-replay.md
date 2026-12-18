# R71 (2026-12-18): the replay launcher and the matches of the RARE fork, commit 4419bc82

Codex: A (FREE against MIX, replayed against Foul Play) FIX FIRST; B (eval.sh, score.py of the RARE fork) FIX FIRST. Each claim checked by me:

| Claim | My check | Done |
|---|---|---|
| A1. The kernel kills a Foul Play parent, its search worker lives on and writes its count after "restarting": the checker voids a sound arm | True. Reproduced with a real fork and SIGKILL: the count came after the marker | `reap`: workers of that instance (name with a closing space, so x1 is not x10) are killed before the marker is written; test with a real killed parent |
| A2. A full scratch disk: Python's logging drops lines silently, 24 of 25 decisions can be missing and the check passes | True from the code: the checker only judges blocks it sees, the audit only asks for more than zero decisions | `room`: every check (each minute, and the final one) first wants 1 GB free where the logs are; less voids the arm. Not covered: a disk that fills and empties again within a minute |
| B1. The scorer of the fork takes any non-empty shard: wrong experiment, void or cut-off games, a partial estimate printed and published as complete | True: score.py checked pair numbers and seeds only, and printed the estimate before "NOT COMPLETE" | score.py now checks shards, pairs, settings, both nets' hashes (before and after play), code, seeds, winners, and only then prints; 13 damaged matches give no number (tests/test_rare_score.py). Not taken over: refusing any void game. The registration counts a void as one half; more than 1 in 1,000 is a fault |
| B2. Two jobs can write the same shard, or both score | True (no lock) | A shard is played in a private folder and published by one rename; the first one counts. The result is published once |
| B3. Win rates per shard are in the logs before the one look; P3 prints a verdict it has no rule for | True (spd_h2h.py prints `summary` per shard) | Cut out of logs and records; P3 and the smoke print no verdict |

Confirmed by Codex as right: the pilot and arm sizes, the order in which everything is stopped, the two hash lists, and R70 5b.

# R73 (2026-12-18 20:29-20:45Z): the repairs checked again, commits 7fa12e97 and 2c17fc0c

Codex: A FIX FIRST, B FIX FIRST. Checked by me:

| Claim | My check | Done |
|---|---|---|
| A2. `room` voids a sound arm if `df` itself fails, or if the disk is short for a moment; FREE plays longer and so meets such faults more often | True that a failing `df` voids. `/tmp` on dove04 is local memory with 86 GB free; `df` on it does not hang. A void sends the whole job back to be played again (the registered way for a fault outside the player), and nobody has seen a result then, so it costs time and does not pick results: the fault does not depend on who wins, only weakly on how long a game takes | Nothing. A change would throw away the trial of the launcher that is running for an event that has not been seen once |
| A3. A worker that changes its command line, hangs in the kernel, or is started by a worker of another name escapes `reap` | True for a made-up process. Foul Play's workers are plain forks that keep the command line (seen on the node) and nothing in Foul Play sets it; a late writer can only void an arm, never hide a fault | Nothing |
| B1. Games of other pairs or another seed can pass, if both arms carry the same wrong seeds; a copied game inside a pair can pass | Seeds: true. A copied game: only by editing the file; the program that writes the rows fills two slots and stops if one is filled twice | score.py now works out the battle seed and both team seeds of every pair itself (the same mix as spd_host.js, tested against it) |
| B4. A shard without the Showdown version, or an old-format file beside the shards, can never be scored | True | A shard without it is not published. An old file gives the refusal with its reason and a person removes it |
| B5. The arithmetic is the registered one | Agreed | |
