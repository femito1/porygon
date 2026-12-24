# SIGHT with the search: is the searching bot better with the network that sees its own Tera types?

Written 2026-12-23, before any game of this test; fixed by the commit that adds this file, before the first shard. This is the "own rule" that PREREG.md promised for the step after a PASS. It replaces the plan written there (Foul Play and G9P4) by P3 and G9P4 first: 504 pairs against Foul Play give about +-3.7 points, which cannot see a gain of 2. Foul Play follows as a check for harm.

**Why.** Raw, the sighted network beats its blind twin (RESULT.md: 52.07 directly, +1.89 [1.44, 2.33] against G9P4). The live bot searches, and its simulator already knows our Tera types, so the search may find the same thing by itself. RARE's raw +2 (against P4) was not found again with the search (+0.11 [-1.43, +1.66], against other opponents). Nothing is assumed to carry.

**Arms.** The live bot's program and settings (64 worlds, 8 turns, `--mean --fast`, P4 in every odd world), as in RARE's search test, with one repair: a blind network next to a sighted one now gets the simulator's exact blind columns. The old view (v21_view) was wrong in rare Illusion cases (found by Codex). Only the network differs between arms; it also plays the simulated opponent in every even world, as live.

| arm | network | sha256 |
|---|---|---|
| sight | SIGHT, 5.690 billion steps, cooled | 7969697382c42b9d |
| blind | BLIND, 5.690 billion steps, cooled | ec449be5143e27a0 |
| live | S, the network the live bot plays now (4.96 billion, cooled) | 363404a17d7a2527 |

**Opponents**, half the pairs each, both searching (4 turns, 32 worlds):
- P3 (620146b08a5302ff): human-trained. It was in the training pool of all three.
- G (b585f6a0914aa997): G9P4 at 3.290 billion steps, the opponent of look 2b, against which the raw gain is known. It descends from P4, which the search simulates; that holds for all arms alike.

**Size.** 375 shards x 8 duplicate pairs for each opponent and arm: 6,000 pairs an arm, 18,000 in all. Seeds 8292000-8292374 (P3) and 8292500-8292874 (G), new, the same teams for all arms. RARE's test had a standard error of 0.69 on a difference with 4,000 pairs an arm, so 0.56 is expected. A true gain of 1.9 is then found 92 times in 100, a true gain of 1 only 43 times.

**Score**, once (`search_score.py`), when all 2,250 shards are there; a broken shard is played again with the same seeds. Not all there for good: no verdict. Each opponent has weight one half. No look at wins before that.

**Rule.** Paired differences, 95% intervals, in this order; the second question gets a verdict only after a yes to the first, so the chance of any false yes stays at 5% (two-sided) without splitting it.
1. sight - live: **BETTER THAN LIVE** if the lower end is above 0; NOT if the upper end is below +1; otherwise OPEN.
2. sight - blind: **SIGHT ITSELF HELPS THE SEARCH** if the lower end is above 0; NOT if the upper end is below +1; otherwise OPEN. Without a yes to question 1 this difference is reported, without a verdict.

What follows:
- BETTER THAN LIVE: Foul Play at 200,000 iterations as a check for harm, then a randomised trial in the arena. No switch of the live network from this test alone. If then question 2 is not a yes, the gain may come from 0.73 billion more steps of training and not from sight; the network may still go to the trial.
- Otherwise the live network stays.

**Diagnostic, no rule:** sight and blind raw against P3, 20,000 pairs each, seed 8291000 (against G it is known).

**Limits.** One training run of each kind; the interval covers the games, not the luck of training. Two opponents of our own making, not arena bots. The live bot stops a search after 19 s, here every search is finished. The arena trial needs a change to `arena.py` first: it loads one network for all arms.

**Checks before the first shard** (`search_check.py`, seeds 8299000-8299003, four pairs each; no result is read):
- the blind network plays the same games, with the same probabilities and values, behind the blind and behind the sighted interface;
- inside the simulated games our own Tera types are those of the real battle, and an opponent's type is shown only once it is used;
- one smoke pair per arm and opponent (seeds 8298000, 8298500).

Outcome, 2026-12-23 16:46Z: passed. The blind network gave bit for bit the same games and (to 6 decimals) the same outputs behind both interfaces, 1,675,971 evaluations; 4 of those positions were ones where the old view errs. Sight: 1,604,374 positions, no own type missing, none of 775,529 of our simulated positions with a type other than the real battle's, no opponent type shown before use. The smoke pairs are played right after this is committed, and the first shard only if all six are complete.

**Checked by Codex (@Inui) before launch.** Taken in: the exact blind columns, the registration of the new shards and their check for errors, live first, G in place of J, no verdict with missing shards, the limits. Not checked by it: the simulator's transitions.

**Change of 2026-12-24, before any score was computed or seen.** The shard live P3-82 crashed four times on two machines: in some position (of the battle or of a simulated one) the program knows no legal move for a player and took the largest of an empty list. The same games come back at every try, so the shard could never be completed, and without it there is no verdict. The DIVERSITY matches met the same case the same night (Ditto as a copy of a disguised Zoroark; netv2_diversity/PREREG.md). Repair, one line of `deep.py`: such a player picks among all moves by the network's probabilities (all equal there), and the simulator turns the pick into a valid or the default move. Checked on parrot: live P3-82 now plays to the end without an error, and the finished shard live P3-84 comes out the same in all 532 records. Shards finished before stay, since none of them can hold such a position. All arms use the repaired program from 04:51Z on; networks, seeds, sizes and rule are unchanged.

**Added 2026-12-24 21:25Z, before any score was computed or seen (asked for by Codex): what "a check for harm" means**, here and in netv2_twin and netv2_size. 504 duplicate pairs an arm against Foul Play at 200,000 iterations, new and live on the same teams, the search as online. D = new minus live. The new one goes on to the arena trial if D is at least -2.5; below that it stops. This is a filter and no proof: a paired difference there has a standard error of about 1.9, so a network that is as good is stopped about 1 time in 10, and one that is 4 points worse still gets through about 1 time in 5. The trial decides.
