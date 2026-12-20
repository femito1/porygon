# THIRD: does a third, different simulated opponent make our search better against somebody it does not know?

Written 2026-12-20 ~00:10Z, before the run. Only the counts of a trial of 144 games were read (126 decisions, 35 with different picks), not who won.

**Why.** CAUSE: moves that look good against our own network are often not good against others. On those positions, at equal computing, adding an opponent helped against the one left out (+0.19, +0.18 a decision, exploratory, `scripts/netv2_rare/RARE-LABELS.md`).
The live bot already simulates two: our network S and the human-trained P4. Before any training with several opponents: does a third one add anything, on new games, where it can count?

**Design** (`measure.py`). New games of S against the JUDGE, both at temperature 0.5. Judge = G9P4 at 3.085 billion decisions, about as strong as S (S wins 53%), not simulated by any arm. So strength is not mixed up with style here.
One decision a game: the first that the live bot would search at or after a random turn from 1 to 30. Search with the live settings (8 turns, equal weights, prior at least 1%, 0.01 x log prior), 64 worlds against each of S, P4, G9s. Each arm uses a part of the same worlds:

| arm | S | P4 | G9s | |
|---|---|---|---|---|
| S | 64 | | | our network alone |
| M2 | 32 | 32 | | the live bot |
| **M3** | 22 | 21 | 21 | the candidate, equal computing |
| SG, PG | 32 / 0 | 0 / 32 | 32 / 32 | which pair |
| all | 64 | 64 | 64 | three times the computing |

Where the arms pick different moves, each picked move is played to the end of the true battle, raw networks, 24 times against the judge and 8 times against S, same dice for all moves. Same picks count as 0. Unit: points per 100 games, for one searched decision.

**Size.** 60 seeds (101 to 160) of 250 games. Expected interval about +-0.08 a decision. Scored once, when all 60 are there; if that is not so by 2026-12-21 12:00Z, then on the seeds that are finished. No look before that.

**Rule.** D = M3 minus M2 against the judge, 95% interval over decisions (one a game):
- **GOOD**: lower end above 0. Then M3 plays whole games against M2, and training against several opponents becomes the first choice for the one big change.
- **NO**: upper end below +0.10 (about 2 points a game at some 20 searched decisions). Then the search keeps its two opponents, and this is no reason for training against more.
- otherwise OPEN.

Fitness: at most 5% of the searched decisions void. Otherwise no verdict.

Reported, no verdict: M2 minus S (does mixing help at all against a strong newcomer), SG and PG minus M2, all minus M3 (more worlds), each also against S.

**Limits.** After the picked move raw networks play on, not the search. The judge learned partly against P4, which favours M2 if anybody. One judge is not the arena; Foul Play is not used.
