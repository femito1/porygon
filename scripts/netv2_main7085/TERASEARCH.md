# TERASEARCH: do the two-sided Tera inputs help with the live search? Registration

Written 2026-12-30, before the match of TERAMATCH is played and before any score of MAIN7085 is opened. Codex astra's decision (docs/council/astra-20261227/DECISION-2.md, section 3). **It is run only if TERAMATCH says ADVANCE.**

**Networks.** The two cooled networks of TERAMATCH (`netv2_teramatch/PREREG.md`): `tera` with the inputs, `control` without, equal training time. And SIGHT, `7969697382c42b9d`, whose games are those of MAIN7085.

**Thinking time.** `control` and SIGHT search with 64 worlds. `tera` gets the largest even number of worlds for which its mean time per request is not longer than `control`'s, on the 200 recorded requests of the arena, by SIZE's method (`time_worlds.py time`), on the idle card on which the match is played, before its first game. The number is measured again on the live bot's kind of card before any arena trial.

**Games.** 6,000 duplicate pairs for `tera` and for `control`: seeds, opponents, program and shards of MAIN7085 (PREREG.md). Before the first game, the start networks of the two trainings (the same function; the new layer still ends in zeros) play four pairs with the same number of worlds: the same games, choices and scores; a value may differ by 0.002 (another path through the same sums, `near.py`).

**Rule**, the one of MAIN7085 applied twice (`score.py`): **ADVANCE** if `tera` minus `control` and `tera` minus SIGHT both have D − 1.96 SE > 0 and in neither comparison an opponent's estimate is below −0.5. Otherwise the inputs do not go online. One score, when all shards are there; no extension.

`tera` minus SIGHT also contains 69M decisions of additional training in both arms; only `tera` minus `control` says something about the inputs.
