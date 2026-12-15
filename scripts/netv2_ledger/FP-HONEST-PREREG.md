# Honest one-turn search against Foul Play

The cooled 4.960B network (sha256 363404a1…, promoted on 2026-12-15 with 52.69% [51.27, 54.10] against the deployment network)
plays Foul Play with honest exact one-turn search: `vs_foulplay.py --player honest` (`extplayer.py`). Each move request is rebuilt
from our client's own message stream (`importer.js`, the arm that matched HONEST at 0.00 [−4.26, 4.26]), 16 worlds, temperature 0.5,
tau 0.01, prior cutoff 1%. Forced switches, locked moves and roots the importer cannot build are played by the raw network.

**Match.** `fp9_honest.sbatch`: the wsp fixed-iteration Foul Play harness (200,000 iterations per 1000 ms of nominal budget, iteration
guard on) with only the client changed, K = 4 Foul Play instances, 504 duplicate pairs (1,008 games), seed **8274960**: the same seed and
pair count as the queued raw arm of the same network (`fpext`, arm g9q), so the teams are paired. Smoke seeds 8266600 and 8266601 excluded.

**Rule.** Paired by team against the raw arm of the same network on seed 8274960:
- SEARCH PAYS if the paired gain is at least +3 points with a 95% lower bound above 0.
- NO GAIN if the 95% upper bound is below +1.
- Otherwise inconclusive at this size.
The absolute score against Foul Play is reported with its interval either way. Our benchmark standing is raw 60.8% (cooled 2.035B), and lookahead2 61.6%.
If the raw arm is void or missing, only the absolute score is reported, against those numbers.
