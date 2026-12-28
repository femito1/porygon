# TRIAL 3: result

Scored once, 2026-12-28 14:08Z, when all 3,000 battles from number 1568103 on were finished (`python -m scripts.pkmnbot.trial_score trial-3 live sight 1568103 3000`), by the rule of [TRIAL3-PREREG.md](TRIAL3-PREREG.md).

| arm | battles | won | losses for another reason than a normal end |
|---|---|---|---|
| live (363404a17d7a2527, blind) | 1,506 | 49.3% | 3 timeouts |
| sight (7969697382c42b9d, sees its own Tera types) | 1,494 | 49.3% | 2 timeouts |

**sight - live, within opponents: +0.02 points, 95% interval [-3.53, +3.58].**

- **SIGHT plays on:** the rule gives the place to the higher estimate, here by a hair.
- **Not "better on the arena": undecided.** The interval holds the +1.48 found offline as well as nothing or a loss. That was known before the start (3,000 battles: standard error 1.75).
- Codex's reading: compatible with both; no more arena battles for this comparison; the network keeps the information that a player rightly has. The main training becomes sighted (`docs/council/astra-20261227/MAIN-LINE-SIGHTED.md`).

The trial's bot left at 14:20:09Z. Between the last of the 3,000 battles and that moment it went on with both arms; those battles do not count here.

## Several battles at once: qualified for three (2026-12-28 14:20Z to 16:57Z)

On parrot, the bot's own machine (A16 card), with the arena's stand-in (`mock_arena.py`), the live search and both networks of the trial; limits fixed before in `lanes_gate.py` (p95 at most 8 s, p99 15 s, the longest under 30 s, at most 1% of searches
cut short, no failure of any kind, at least 1,000 answers a network).

| battles at once | battles an hour | sight: p50 / p95 / p99 / longest answer (s) | live: p50 / p95 / p99 / longest (s) | timeouts, wrong or lost answers | |
|---|---|---|---|---|---|
| 1 | 94.9 | 2.11 / 4.47 / 6.55 / 8.21 | 1.99 / 4.00 / 5.90 / 8.40 | 0 | |
| **3** | **226.6** | 2.77 / 5.66 / 8.05 / 10.13 | 2.77 / 5.44 / 8.07 / 9.35 | 0 | **passes** |
| 5 | 200.6 | 4.42 / 8.52 / 11.87 / 15.64 | 3.99 / 7.51 / 10.83 / 13.33 | 0 | fails: p95 8.52 > 8, and fewer battles |

The arena will give fewer battles an hour than the stand-in, because the opponents there think too and have to be free. The bot is ready for three; the account's "Battles at once" is for its owner to set.

**Where the bot changes (for every later comparison): from battle 1685398 on, 2026-12-28 16:58Z,** the sighted network (7969697382c42b9d) alone, the corrected power of attacks that go by weight (`e7b0d3d`), three search workers.
