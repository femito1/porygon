# TWIN: does our search get better when only the simulated opponent sees its own Tera types?

Written 2026-12-24, before any game of this test and before any score of SIGHT with the search was opened (netv2_sight/SEARCH-PREREG.md); fixed by the commit that adds this file.

**Why.** The live bot plans against a copy of itself (even worlds) and against the human-trained P4 (odd worlds). Both are blind to the Tera types of the Pokemon they play, while a real opponent knows its own. In arena games the turns in which the opponent uses Tera cost us 4.5 points of expected win chance each, against 0.9 when we play a copy (netv2_arena/WHERE-RESULT.md; exploratory, and no cause: a player may use Tera when it is already winning). SIGHT's search test changes our own player and the simulated one together. Here our player stays as it is. (Idea: Codex, checked by Claude.)

**Arms.** Both are the live bot's program, settings and network S (363404a17d7a2527, 4.96 billion steps, cooled): 64 worlds, 8 turns, `--mean --fast`, P4 in every odd world. Our own moves and every value come from S.

| arm | the simulated opponent in the even worlds |
|---|---|
| live | S, as today |
| twin | T = SIGHT, 5.690 billion steps, cooled (7969697382c42b9d): it sees the Tera types that the sampled world gives its team |

**Opponents**, half the pairs each, both searching (4 turns, 32 worlds), as in SIGHT's search test: P3 and G (G9P4 at 3.290 billion steps). Their networks are blind too, but their search knows their own types.

**Size.** 750 shards x 8 duplicate pairs for each arm and opponent = 12,000 pairs an arm. Half on the seeds of SIGHT's search test (8292000-374, 8292500-874), where the live arm is already played by the same program; half on new seeds (8293000-374, 8293500-874), where both arms are played: 2,250 shards to play. From SIGHT's expected standard error (0.56 with 6,000 pairs) about 0.40 is expected, so a true gain of 1 is found 71 times in 100, a true gain of 1.5 96 times.

**Rule.** D = twin minus live, paired by seed and pair, equal weight for the two opponents, 95% interval, all shards required, scored once (`score.py`):
- **BETTER**: lower end above 0. Then Foul Play at 200,000 iterations as a check for harm and a randomised trial in the arena.
- **NOT WORTH IT**: upper end below +1. Dropped.
- otherwise **OPEN**: the live bot stays, no further games for this idea.

**Played whatever SIGHT's search test says** (changed 2026-12-24 ~20:10Z, before any score of SIGHT's search was opened and before any game here; found by Codex). First it was to be played only if SIGHT did not beat live. That would have let a lucky live arm, which is used again here, both start this test and make it harder to pass. The half on new seeds is reported next to the result.

**Reported without a rule** (added before any score was opened; Codex's idea): SIGHT's own arm minus twin on the 6,000 pairs that both play. There the simulated opponent is the same, T, and only our own player and its values differ (T against S). It shows which role a gain of SIGHT comes from.

**Checked by Codex (@Enji) before the start:** the whole main loop against a made-up host: the mirror plays only the opponent in the even worlds, gives no value, and every network sees its own kind of row; pairing, seeds and scorer on made-up results.

**Limits.** T also had 0.73 billion more steps than S, so a yes would not prove that sight is the reason; it would still be a better bot. One training run of T. Two opponents of our own making. The program runs every search to its end; the live bot stops after 19 s.

**Checks before the first shard:** (1) the new program without `--mirror` gives a finished live shard again, record for record; (2) with S itself as the mirror it gives the same shard too, up to rounding (S then sees its positions in other batches, so single records may differ in the last digit, and a game may part where two moves were level; I read this one before the file GO allows the matches); (3) one smoke pair for each kind of task (seed 8298000, 8298500) without errors. No result is read.

**Note of 2026-12-25, about 600 of 2,250 shards, no score read:** `mkdir` on the shared disk is not a safe lock: two workers that reach for the same shard within a second can both get it. Five of the first 596 shards were played more than once. The copy that is finished first counts, whatever it holds; the others are left in `run/parts` and are not read. In one shard two workers wrote the same file at the same moment, which left 8 stray bytes after a whole compressed file; they were cut off (records unchanged, the original is in `aside/`). The other 595 files read clean, and the scorer stops, without a number, on a file that does not. From 17:00Z on such double plays grew to about one shard in ten, because the two machines walked the same list in the same order. Since 19:07Z parrot takes the list from its end (`run.sh back`): the same shards, commands and seeds.

**Before the score, 2026-12-27.** All 2,250 shards were finished at 15:04Z. Read whole one by one: 2,247 were clean; `twin-TP3-314`, `twinnew-G-122` and `twinnew-TG-122` had 3, 2 and 2 stray bytes after the end of a whole file (two workers with one claim, as noted above; checksum good, 16 games each). The bytes were cut off, the records are unchanged, the originals lie in `aside/`. The registered files (`REGISTRATION.sha256`) all check.
