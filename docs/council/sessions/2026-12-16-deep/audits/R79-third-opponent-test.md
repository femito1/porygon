# R79 · The test of a third simulated opponent (THIRD)

Codex read plan, code and scorer two minutes after the first start. No result had been read by anybody. I checked each point, stopped that run and started again with new seeds.

| Finding | Resolution |
|---|---|
| Seeds 101 to 106 are games already used for RARE, where the idea comes from. | Correct. New seeds 5001 to 5200; the scorer accepts only these, with 125 games each and the four registered networks in order. |
| A side arm without enough worlds throws away the decision also for the rule, even where M2 and M3 pick the same move. | Correct; seen in the first minutes (2 void decisions). Only M2 and M3 can void a decision now. A void decision with M2 = M3 counts as 0. The scorer prints how far the lost ones could move the result. |
| The judge started from P4, was held near it and trained against it. | Correct, the plan understated it. The bias can go either way. No training with several opponents before the gain shows again against an unrelated opponent. |
| At +-0.08 the test finds +0.10 only about 7 times in 10; with a smaller interval GOOD and NO can both apply. | 25,000 games instead of 15,000 (about +-0.06, 9 in 10). GOOD goes first; a gain surely below +0.10 is called small; OPEN says nothing either way. |
| Routing of opponents, shared worlds, temperatures, life cycle of the games. | No fault found. |

Checked after the repair: the scorer on made-up results (no gain, large gain, small gain, 30% void); 144 trial games with other seeds: 122 decisions, 0 void, 0 errors.
