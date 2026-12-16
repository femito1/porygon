# DISTILL2: can the network learn from the playout search?

Written 2026-12-16, before any label except a smoke run (seed 999601). The first distillation was null: its teacher (one-turn search, about +9 points) moved the student by nothing,
with 35,387 training roots. This teacher is worth about +16 over the raw network in the screen, and there are about 8 times as many roots.

**Labels** (`deeplabels.py`): raw self-play of the deployed network (cooled 4.960B, sha 363404a1...) at temperature 0.5. Every joint decision of both seats with at least 2 moves of
probability >= 0.01 (at most 8) is searched from that seat's own information: 32 worlds, 4 turns, Rust simulator. 340 shards of 30 games, seeds 8311000 + shard, about 300,000 roots.
The last 20 shards are held out. At least 98% of the shards, and all of the held-out ones, must be there.

**Training** (`distill2.py`): cross-entropy to the network's own temperature-1 policy with the menu's mass redistributed in proportion to prior x exp((Q - max Q) / 0.04), Q after 4 turns;
squared error to the original critic. AdamW 3e-5 falling to 0, batch 512, 4 epochs, the point with the lowest held-out cross-entropy is kept. Also run, for the learning curve
only (no games): the same with 40 and 120 training shards. If the held-out cross-entropy closes less than 5% of the gap to its lowest possible value, training on labels of this kind
is reported as not generalising, and the match below is still played once for the primary.

**Matches** (`h2h.py`), seat-swapped, temperature 0.5:
1. Student raw against parent raw, 2,000 pairs, seed 8268500. **TRANSFERS** if at least 52% with a 95% lower bound above 50%. **DEAD** if the upper bound is below 51%. Otherwise OPEN.
2. Only after TRANSFERS: student with the search against parent with the same search (1,000 pairs, registered separately), and Foul Play.

After TRANSFERS the loop is repeated with the student as the network that plays, searches and is searched for.
