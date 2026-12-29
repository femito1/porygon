# COUNTER: result (first look, scored once, 2026-12-29 23:18Z)

**CLOSED FOR BUDGET.** Always searching the other version of the network's favourite move (with instead of without Terastallizing, or the reverse) showed no gain at the first look, so by the rule (PREREG.md: D <= 0) the other 4,800 pairs an arm are not played. By the same rule this does not say that the idea cannot work. It is not put online.

## Numbers (3,200 duplicate pairs an arm, all 640 shards, both sides searching, network 7969697382c42b9d in both arms)

| | mean of the two | against P3 (human-trained) | against G (G9P4 at 3.290B) |
|---|---|---|---|
| without the option (64 worlds) | 58.69 | 62.78 | 54.59 |
| with the option (38 worlds) | 58.32 | 62.66 | 53.97 |
| **with − without** | **−0.38 [−1.46, +0.71]** | −0.12 ± 1.53 | −0.62 ± 1.54 |

95%, two-sided; SE 0.554. The file: `~/porygon-runs/counter/LOOK1.txt` on the cluster (sha256 56595ac9...).

## How to read it

- A gain above +0.71 points is not compatible with these games at 95%. The size worth finding was +1.
- The comparison is for equal thinking time. The extra branch, and the searches that the bot otherwise skips, cost 26 of the 64 worlds. The test cannot tell whether the added move helps a little and the fewer worlds cost as much, or whether neither matters.
- The estimate that made it worth a test (38 of 2,972 recorded choices changed, +0.096 points a decision) came from simulations that share the value network and the opponents with the search. It did not carry over to won games.
- Limits: two opponents of our own making, one network, no arena games.

Cost: about 33 T4-hours on dove01 (12-28 14:20Z to 12-29 23:19Z), 3.3 of them for the timing.
