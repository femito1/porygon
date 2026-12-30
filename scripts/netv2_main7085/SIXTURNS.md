# SIXTURNS: two turns less for sixteen worlds more. Registration

Written 2026-12-30, before any score of MAIN7085 is opened and before any timing. Codex astra's idea and rule (docs/council/astra-20261227/DECISION-2.md, section 4). It is played after MAIN7085's games, and after TERASEARCH if that is run.

**Question.** The search plays each candidate move eight turns ahead in 64 drawn worlds and takes the mean of the eight values. In a pilot, six, eight and sixteen turns chose equally well (+11.35 [6.90, 15.73], +10.78 [6.28, 15.32], +11.27 [6.14, 16.31] points over one turn, 2,473 decisions; `docs/council/sessions/2026-12-16-deep/TERMINAL-PILOT.md`). Are 80 worlds of six turns better than 64 of eight?

**The change.** Six turns, 80 worlds, the mean of the six values. Network (SIGHT, `7969697382c42b9d`) and everything else as they are. No other number is tried.

**First gate, thinking time.** On the 200 recorded requests of the arena, both searches in turn on one idle card, three passes: the middle pass's mean time of the new search must not be longer than the live one's (`time_worlds.py time … '{"weights": [six times 1/6]}' 80`). If it is longer: **CLOSED**, no game is played.

**Games.** 6,000 duplicate pairs with the new search; the live search's are those of MAIN7085's incumbent: the same seeds, opponents, program and shards.

**Rule**, the one of MAIN7085 (`score.py DIR SIGHT H`): **ADVANCE** if D − 1.96 SE > 0 and neither opponent's estimate is below −0.5; otherwise the live search stays. One score, when all shards are there; no extension. ADVANCE earns the check for harm against Foul Play, then an arena trial.

Codex expects 0 to 0.7 points, with low confidence. With a half-width of about 1.1 points the test will most likely not show a gain of that size; that is accepted in advance and no reason to play on.
