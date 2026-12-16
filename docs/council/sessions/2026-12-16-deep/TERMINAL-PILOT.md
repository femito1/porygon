# TERMINAL pilot (stage 1): looking past 6-8 turns gains nothing (2026-12-16)

40 of 40 shards, 1,000 games, 2,473 decisions, 128 sampled worlds and 128 true battles per move. Points per game, first order, against the critic after one turn:

| method | minus BASE |
|---|---|
| 2 turns | +4.12 [0.83, 7.51] |
| 4 turns | +9.37 [5.15, 13.61] |
| 6 turns | +11.35 [6.90, 15.73] |
| 8 turns | +10.78 [6.28, 15.32] |
| 16 turns | +11.27 [6.14, 16.31] |
| to the end of the battle | +8.62 [3.34, 14.03] |
| fitted blend | +9.68 [5.10, 14.31] |
| one turn, 64 instead of 128 worlds | +0.03 [-1.04, 1.18] |
| the best move by the truth | +38.12 [32.36, 44.24] |

In 21.7% of the decisions every move has the same true result.

**Reading.** The pilot names H6, but its lead over 4, 8, 12 and 16 turns is far inside the noise. Stage 2 as registered would compare H6 with one-turn search, and the 8-turn search has meanwhile beaten
one-turn search in 1,000 real pairs (+6.95), so **stage 2 is not run** (a deviation from the plan: it would answer a question that is already answered, for about 1,500 shards). No claim
is made from the pilot beyond: no sign that playing on to the end picks better than 8 turns. More worlds did not help the one-turn estimate; this was not tested at 8 turns.
The large gap to the truth is not more turns. `scripts/netv2_belief` measures how much of it is hidden information.
