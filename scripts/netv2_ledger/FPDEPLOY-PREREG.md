# FPDEPLOY: should cooled 4.960B replace the deployed cooled 2.035B? (registered 2026-12-15, before any game)

The earlier lane (fpext) gave no answer: the deployed network's match ended with 463 complete pairs of the 480 it needed. Foul Play had crashed (a
division by zero in its own code), and our launcher's restart loop died with it (`set -e`), so its remaining games were never played. Its rules allow no replay, so this is a new match on new teams. Known
beforehand: 4.960B beats 2.035B head to head, 52.69 [51.27, 54.10]; on the 463 pairs it led by +4.10 [+0.02, +8.18]. Those pairs are not used here.

**Match.** new = cooled 4.960B (sha256 363404a1…), old = cooled 2.035B (sha256 de82e0dd…), both raw at temperature 0.5, against Gen 9 Foul Play at a fixed
200,000 iterations per nominal second. 8 blocks × 252 team pairs = **2,016 pairs (4,032 games) per network**, seeds 8267300 + block. Both networks play the same teams in
a block, one block after the other in alternating order, 6 Foul Play instances, on the data host. The expected 95% interval on the paired difference is ±2 points,
with about 98% power at a true +4.

**Foul Play's crashes** (`fp9_deploy.sbatch`). Foul Play's choices are unchanged. After a crash it now restarts, and the other instances
play on from a shared budget. A battle counts as finished only if Foul Play's own log says it played it to the end. A pair with an unfinished battle in either arm is left
out of the primary result, because the win is then a gift, whatever the cause. Reported beside it: pairs left out by arm, and the same contrast and decision as
played, with every gifted win turned into a loss in both arms, in the new arm only, and in the old arm only. If the decision is not the same in all of these, it is reported as fragile.

**Blocks.** A block is valid with at least 95% of its pairs complete, server and client agreeing on every battle, swapped teams and a passed iteration check. A
crashed battle that the server's records do not confirm also makes it invalid. An invalid block is replayed once with the same seed. That is decided without looking at the score. A block still invalid in either arm is dropped
from both. At least 1,700 pairs are needed for a decision.

**Decision** (`fpdeploy_verdict.py`), on the paired difference new − old, 95%:
- **PROMOTE** if the lower bound is above 0: better against Foul Play.
- **PROMOTE** if the lower bound is above −3: less than 3 points worse here, and already better head to head. If the two were exactly equal here, this has about 85% power.
- **KEEP** the deployed network otherwise.
Either promotion also needs the new network's own lower bound against Foul Play above 50%. The search bot is a separate question, already answered for 4.960B
(+5.56 [1.98, 9.13] over its raw play, OVERNIGHT-RESULT.md). Forecast (Claude): +3.
