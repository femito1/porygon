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
