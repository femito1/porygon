# SIZE: is our network too small?

Written 2026-12-24, before any training or game of this test; fixed by the commit that adds this file. Asked by the user: the arena's first bot is said to have 70 million parameters, ours has 5.8.

**Question.** After the same GPU time of the same training from the same start, does a network twice as wide make the searching bot stronger at the same thinking time?

**Start.** SIGHT at 5.685 billion steps, before its cooldown (a99f350ed3659e31): the strongest network we have raw, and it sees its own Tera types. `widen.py` makes the big one: every channel of the body and every attention head is doubled, and what reads the copies shares its old weight between them unevenly at random. It plays exactly the same at first (`test_widen.py`); the noise lets training pull the copies apart.

| arm | width | parameters | steps |
|---|---|---|---|
| small | 256 | 5.8M | 300M |
| big | 512 | 19.5M | as many as fit in the same training time |

**Training** (`train.sh`), one T4 and 12 cores each, the same recipe and frozen pool as SIGHT, the same seeds in both arms (a new one for every stage and restart); differences to SIGHT's run for both arms alike: smaller micro-batches (memory only), an empty optimizer.
1. Warm: 1.5M steps at a seventh of the rate, because the optimizer starts empty.
2. Rate: 1M steps. The big network tries 7e-5, 5e-5 and 3.5e-5: a wider network moves further at the same rate. Taken is the rate whose KL per update is nearest to the small network's at 7e-5. The measured speeds fix the big one's steps to the half. Both by `rate.py`, from the trainers' logs, without a game. The logged KL is only an estimate, so the share of clipped updates and the gradient norm are looked at too and reported, and a choice at the edge of the grid is said to be one. The trials of the rates not taken are extra time, not extra training.
3. Main to half, look 1, main to the end, then a cooldown of 5M steps (big: its share). The big one slows down as the pool fills with wide networks, so after look 1 the time spent by both is counted from the logs and the big one's end is set so that both get the same time in all (`rate.py half`).

**Look 1, half way, raw networks**, big against small directly, 40,000 duplicate pairs (about +-0.32), temperature 0.5. Only a way out, a matter of budget: if the upper end of the 95% interval is below -1, the test ends as STAY SMALL FOR NOW. (Not below 0: two forks of one network already differ by about 0.7 raw by the luck of training, one standard deviation, and raw play is not what is judged.) Otherwise the training goes on, whatever the number.

**Final, with the search.** The live bot's program against P3 and G as in netv2_sight/SEARCH-PREREG.md, on the seeds of netv2_twin/PREREG.md: 12,000 pairs an arm. small: 64 worlds. big: the largest even number of worlds, at most 64, whose mean time per request is not above small's. Every request counts, also those that a network answers without a search: the two may search different positions, and time per searched decision would favour the one that skips the hard ones. Measured before the first game with the live player's own code, one request at a time, on the same 200 recorded requests, fixed before the first timing, on the same warm and otherwise idle card, the two networks in turn, three passes, the middle one counts. Reported for each: how often it searches, mean and 95th percentile, and whether the live bot's 19 s would ever cut it short. D = big minus small, paired, equal weight for the opponents, 95% (about +-0.8), scored once:
- **BIGGER**: D at least +1.5 and the lower end above 0. Then both arms are trained and played again with other seeds. If the second D by itself has its lower end above 0, and the mean of the two is at least +1.5, a network of about 70M is planned. (Not the mean alone: a lucky first +3.4 and a second of -0.3 would pass that; found by Codex.) (With a true gain of 1.5 the first step alone is passed only every second time: this is a high bar on purpose, because 70M would take most of our machines.)
- **STAY**: upper end below +1.
- otherwise **OPEN**; we stay at 5.8M for now.

Reported without a rule: the raw match at the end, big and small against the live network (the live arm of netv2_twin, the same seeds, if it was played), both at 64 worlds if D is positive. A final network goes online only through the usual way: Foul Play as a check for harm, then a randomised trial in the arena.

**Equal time** is checked at the end from the logs (`rate.py end`): if the two arms' training times differ by more than 5%, the verdict is given with that said next to it, and a BIGGER with more time for big does not count. The time of the rate trials not taken is reported apart. During the warm stage the memory and the speed are looked at; a run that does not fit a T4 is changed for both arms alike before its half.

**Checked by Codex (@Enji) before the start**, three rounds: restarts, seeds, saved states, the time split, the way out, the widening at full size (largest difference 3e-7), how fast the copies part (2.6% after twelve steps).

**What this can not show.** One training run of each kind: the interval covers the games, not the luck of training (forks of the same network differed by 0.5 raw, one standard deviation). A no speaks for about five days of T4 time and this recipe; a big network may need billions of steps. The start was found by a small network, which may hold the big one back. Width only: more layers did not help to judge positions (netv2_depth).

**Changes of 2026-12-25, 02:50Z and 03:40Z, before any score, any chosen rate and any speed that counts: how the old opponents are kept.** In the warm stage the trainers did 50 to 430 steps/s (about 550 is usual for the small one). Two causes, both ours:
- *Too few opponents on the card.* The games use about 42 different ones at a time (14 fixed, about 28 old versions), and the runner kept 32 (DIVERSITY: 96; cut to 32 before the start for the wide nets' memory). So they were thrown out and loaded again at every step. Back to 96.
- *The shared disk.* The trainer looks at all 2,000 files every 10 s, and pool (25 GB), its own copies in memory (464 nets) and the rest do not fit into the job's 48 GB together. Now the stage's pool is copied to /tmp (memory) before a start, the trainer reads it there without copies of its own (`--snapshot-cache-cpu 0`), and new snapshots go back to the shared disk every minute. Same files, names and times.

The speeds decide the big one's share of the steps, so they must depend on the networks only. The choice of opponents is the same as before. Both arms alike, from the stage after `warm` on; `warm` was finished the old way in both. The first tries at the small one's rate stage (a few updates) are thrown away and that stage starts again with its registered seed.

**Change of 2026-12-25, 19:04Z, before any game or score: the chart file.** From about 16:00Z the shared disk was so slow that the trainers stood still for minutes between updates (164 and about 160 steps/s logged; games and learning themselves took the same time as before). The reason: TensorBoard opens its file anew for every number it writes, about 1.5 s each then, and the trainer waits when its queue is full. The file now lies in the machine's memory, with a link in its old place; both trainers ran on through the swap, nothing was restarted, and a few chart numbers are missing. `train.sh` does the same for later stages. Nothing that a network learns from is touched. The time each arm gets is counted with the median speed of every 50 updates, so stalls of single updates do not count; that the slow hours do not tilt it is checked in the logs before the big one's share is fixed at the half.
