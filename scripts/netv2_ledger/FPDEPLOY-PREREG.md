# FPDEPLOY: should cooled 4.960B replace the deployed cooled 2.035B? (registered 2026-12-15, before any game)

The earlier lane (fpext) gave no answer: the deployed network's match ended with 463 complete pairs of the 480 it needed. Foul Play had crashed (a
division by zero in its own code), and our launcher's restart loop died with it (`set -e`), so its remaining games were never played. Its rules allow no replay, so this is a new match on new teams. Known
beforehand: 4.960B beats 2.035B head to head, 52.69 [51.27, 54.10]; on the 463 pairs it led by +4.10 [+0.02, +8.18]. Those pairs are not used here.

**Match.** new = cooled 4.960B (sha256 363404a1…), old = cooled 2.035B (sha256 de82e0dd…), both raw at temperature 0.5, against Gen 9 Foul Play at a fixed
200,000 iterations per nominal second. 8 blocks × 252 team pairs = **2,016 pairs (4,032 games) per network**, seeds 8267300 + block. Both networks play the same teams in
a block, one block after the other in alternating order. Several lanes may share the blocks (6 Foul Play instances on the data host, up to 24 on an extra allocation). Each block is played
by one lane: both networks, all tries, same machine and number of instances. If a lane dies, its unfinished block is released by hand and
played again from the start, both networks, without looking at any score. Foul Play's iterations are fixed, so its strength does not depend on the machine. The expected 95% interval on the paired difference is ±2 points,
with about 98% power at a true +4.

**Games that were not played** (`fp9_deploy.sbatch`). Foul Play's choices are unchanged. After a crash it now restarts, and the other instances play on from a shared
budget. A game counts as played only if the server ended it on the board (no forfeit, timer or crash message) and Foul Play's own log followed it to the end. The primary
result has the pairs whose four games were all played. Beside it: the result as recorded, and the worst and best cases for the new network over **every planned
pair**, where each game that was not played or never finished goes against it, or for it, in both arms.

**Blocks.** A block is valid with at least 95% of its pairs complete, server and client agreeing on every battle, swapped teams, a passed iteration check, and every
crash placed in a battle or between battles. An invalid block is replayed with the same seed, at most twice, and that is decided without looking at the score. All
replays are reported. A try is stopped after 4 hours (a block takes about 1.6). Every exit of Foul Play is logged by the launcher. There is no decision until all 8 blocks are valid in both arms: if one still is not, the cause is found first and the lane goes on from there.

**Decision** (`fpdeploy_verdict.py`), on the paired difference new − old, 95%:
- **PROMOTE** if the lower bound is above −3 (less than 3 points worse here, and already better head to head) **and** it still is in the worst case for the new network.
  Reported as "better against Foul Play" if the lower bound is above 0. If the two were exactly equal here, this has about 84% power.
- **KEEP** the deployed network otherwise, saying so if games that were not played could have changed it.
Promotion also needs the new network's own lower bound against Foul Play above 50%, in both. The search bot is a separate question, already answered for 4.960B
(+5.56 [1.98, 9.13] over its raw play, OVERNIGHT-RESULT.md). Forecast (Claude): +3.
