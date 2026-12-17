# DEPTH: more layers do not let the network judge better (2026-12-17). NOT DEPTH, no fork

Rule: `scripts/netv2_depth/PREREG.md`. 20.48 million positions learnt once each, then 20,000 new games (1,467,121 positions). Loss on "who wins", thousandths of a nat:

| network | loss |
|---|---|
| teacher (G9q 4.960B as it is) | 478.88 |
| late4 | 476.99 |
| late8 | 477.16 |
| early4 (from 0.605B) | 481.48 |
| new4 / new8 (from nothing) | 491.61 / 491.77 |

- Scale, late4 over early4: +4.49 [3.72, 5.28].
- 8 layers over 4, late: **-0.17 [-0.43, +0.09]**, a share of -0.04 [-0.10, 0.02] of the scale. From nothing: -0.16 [-0.98, +0.62]. Both upper bounds are below a quarter of the scale: NOT DEPTH.
- The new 8-layer network did copy the player's choices better (376.9 against 384.6); that is not what the rule judges.

**The running loss misled.** At 9 million positions late8 led late4 by 6 thousandths on the training stream, and the user was told that it looked promising. The lead was gone in the last batches and on the new games. A possible reason, not tested:
the stream holds several positions of one game in neighbouring batches, so a bigger network can recognise a game whose winner it has just seen. Only the new games count.

**Limits.** One seed, 20 million positions, judging and not choosing moves. It does not rule out that depth would help in a run of billions of decisions; it gives no ground for paying for one.
