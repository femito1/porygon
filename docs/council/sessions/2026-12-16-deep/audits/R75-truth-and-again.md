# R75: kill or keep the test of playouts against what really happened (2026-12-18). Codex's attack and my check of each claim

**Asked:** the reading of the learning curve, and TRUTH: score every variant of our playouts by how well it predicts what really happened in our 2,880 recorded arena games, and take the best predictor.

| Claim | My check | Holds? |
|---|---|---|
| The last doubling of the learning curve (+1.8 points) stays "undecided"; the schedule differs between the points and 0.2 points would cross the line | the rule asks for +2; the warm-up is 5 epochs at 10k lessons and 0.32 at 162k (learn.py); the last point is one run | yes: not rounded up |
| No useful top tail should be expected from more labels | top 5% about 0 at every size (se 0.005) | yes, as far as measured |
| TRUTH scores only the move that was played; an offset shared by all moves does not change which is best | the recorded game has one move per decision; BLIND needed playouts of both moves for that reason | yes |
| A better predictor can play worse | INFORMED predicted better and lost 2.95 points [-5.41, -0.49] in its match | yes, our own counterexample |
| Leaving out worlds that contradict the rules changes the distribution of the sets | worlds.js refuses and draws again | yes |
| BLIND's numbers: +3.19 falls to +1.97 when judged by independent worlds | RARE-LABELS.md, score.py of netv2_blind | yes |
| Pilot instead: 512 fresh games in-house, disagreements judged by 32 paired continuations to the end, a live trial only if the lower bound is above +2 per 100 games | sound, but it measures one more variant, not an assumption | kept in reserve |
| Never tested: our simulated self goes on with the raw network, so moves that need a precise follow-up look worse than they are. His guess: 20% of games x 12 points = +2.4 | both numbers are guesses, as he says. Proposed in R50 (test 3) and in the councils of 12-14 and 12-15; no result of it exists in the repository | yes |

**Decision.** TRUTH is killed before any run. The last row becomes a measurement of its own: AGAIN (`scripts/netv2_again/`).
