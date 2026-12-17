# DEPTH: does the number of layers limit what our network can judge?

Written 2026-12-17, before any result. Our network has 4 transformer blocks (feed-forward as wide as the block). Only a wider network was ever tried (BIGNET, imitation of 7 million human decisions: no gain, short of data).
Working something out takes steps, and steps take layers. The November council withdrew a depth fork because a failure of slowly starting new layers would show nothing, and asked for evidence of a limit first. This is that evidence.

**Games.** Cooled G9q at 4.960 billion plays itself without end (temperature 1). Every position is learnt from once, so nothing can be learnt by heart. Targets: who won the game (binary cross-entropy) and the player's own
probabilities (KL, so that the body must serve both heads as in training). Same positions, same order, batch 4,096, AdamW, cosine to 0.

| arm | begins as | layers | rate |
|---|---|---|---|
| `late4` | G9q 4.960B | 4 | 7e-5 |
| `late8` | the same, with 4 blocks added that change nothing at first | 8 | 7e-5 |
| `early4` | G9q 0.605B | 4 | 7e-5 |
| `new4`, `new8` | random | 4, 8 | 3e-4 |

Then all are frozen and scored on new games. **Measure**: loss on "who won", paired, 95% over games. The scale is `early4` - `late4`: what 4.4 billion decisions of self-play added to the ability to judge, after the same lessons.

**Rule.**
- DEPTH LIMITS: `late8` is better than `late4` by at least a quarter of the scale, lower bound above 0, and the same holds for `new8` over `new4`. Then a fork of G9q with added layers is prepared for a 72 h slot (its own rule).
- NOT DEPTH: upper bounds of both below a quarter of the scale. No fork on this ground.
- otherwise OPEN.

**Limits.** Judging positions is not choosing moves. 8 layers also have 3.1 million more parameters, so a pass speaks for "more layers", not for depth against width. One seed. A pass does not price the slower play of a deeper network.

**Fixed before the run, after Codex's review and a trial of 40,960 positions** (audit R57): games of a crashed worker are dropped (their positions would have got the next game's winner); the rule treats both pairs alike and compares with the
scale within the same resample. Not taken: judging by search matches with the critic swapped, since critics were already found to change fewer than 2% of the decisions there (VALUEFIT2). Size: 20.48 million positions, 20,000 games to score.
