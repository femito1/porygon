# SIZE: is our network too small?

Written 2026-12-24, before any training or game of this test; fixed by the commit that adds this file. Asked by the user: the arena's first bot is said to have 70 million parameters, ours has 5.8.

**Question.** After the same GPU time of the same training from the same start, does a network twice as wide make the searching bot stronger at the same thinking time?

**Start.** SIGHT at 5.685 billion steps, before its cooldown (a99f350ed3659e31): the strongest network we have raw, and it sees its own Tera types. `widen.py` makes the big one: every channel of the body and every attention head is doubled, and what reads the copies shares its old weight between them unevenly at random. It plays exactly the same at first (`test_widen.py`); the noise lets training pull the copies apart.

| arm | width | parameters | steps |
|---|---|---|---|
| small | 256 | 5.8M | 300M |
| big | 512 | 19.5M | 300M x (its speed / the small one's speed) |

**Training** (`train.sh`), one T4 and 12 cores each, the same recipe and frozen pool as SIGHT, the same seed; differences to SIGHT's run for both arms alike: smaller micro-batches (memory only), an empty optimizer.
1. Warm: 1.5M steps at a seventh of the rate, because the optimizer starts empty.
2. Rate: 1M steps. The big network tries 7e-5, 5e-5 and 3.5e-5: a wider network moves further at the same rate. Taken is the rate whose KL per update is nearest to the small network's at 7e-5. The measured speeds fix the big one's steps. Both by `rate.py`, from the trainers' logs, without a game. The trials of the rates not taken are extra time, not extra training.
3. Main to half, look 1, main to the end, then a cooldown of 5M steps (big: its share).

**Look 1, half way, raw networks**, big against small directly, 40,000 duplicate pairs (about +-0.32), temperature 0.5. Only a way out: if the upper end of the 95% interval is below 0, the test ends as STAY SMALL FOR NOW (no gain in sight after about three days of GPU time). Otherwise the training goes on, whatever the number.

**Final, with the search.** The live bot's program against P3 and G as in netv2_sight/SEARCH-PREREG.md, on the seeds of netv2_twin/PREREG.md: 12,000 pairs an arm. small: 64 worlds. big: as many worlds (at most 64) as give the same mean time per searched decision as small on the same 200 recorded decisions on the same idle card, measured before the first game. D = big minus small, paired, equal weight for the opponents, 95% (about +-0.8), scored once:
- **BIGGER**: D at least +1.5 and the lower end above 0. Then the same again with another seed; if that agrees, a network of about 70M is planned.
- **STAY**: upper end below +1.
- otherwise **OPEN**; we stay at 5.8M for now.

Reported without a rule: the raw match at the end, big and small against the live network (the live arm of netv2_twin, the same seeds, if it was played), both at 64 worlds if D is positive. A final network goes online only through the usual way: Foul Play as a check for harm, then a randomised trial in the arena.

**What this can not show.** One training run of each kind: the interval covers the games, not the luck of training (forks of the same network differed by 0.5 raw, one standard deviation). A no speaks for about five days of T4 time and this recipe; a big network may need billions of steps. The start was found by a small network, which may hold the big one back. Width only: more layers did not help to judge positions (netv2_depth).
