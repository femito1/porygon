# R58: Codex on the FREE result, the Foul Play follow-up and DEPTH

2026-12-17, after FREE was scored and before any FPFREE game. Codex's main points, each with my check (code read, cluster files compared, FREE's 2,000 games counted again).

| Codex | my check |
|---|---|
| "MIX could never have played those moves" is too strong: with one move above 1% it plays a sample, 0.9% for a move at 0.9% | **Right.** The prior is already at temperature 0.5 and is sampled as it is (`deep.py:279`). FREE-RESULT.md corrected, with a count of both kinds of decision: 4.94 of the 7.51 picks below 1% per game come from decisions MIX skips |
| The scorer counts a prior of 0.996% as 1.00% | Right (four decimals are stored); negligible |
| A wider menu can lose worlds for all moves, or the whole search | Right by the code: a world counts only if every move has a score. Part of what FREE is; FPFREE reports the fallbacks (FPMIX: 75 of 36,602 decisions) |
| With the original two-arm critical value the lower bound is still about +1.64 | Right: 4.75 - 2.24/1.96 x 2.72 = 1.64 |
| P3 and P4 are relatives, transfer is open | Right, already in the result's limits |
| Verify that FPMIX and FPFREE use the same artifacts | **Done.** Same net.pt and P4.pt; of the registered files only `deepplayer.py` differs (the log floor), two are new. Foul Play, its engine, the iteration wrapper, Node and the shared scripts have no file newer than FPMIX's registration. The eval server has new files only under `config/` and `.git/objects`, all but one from FPMIX's own start |
| The iteration check accepts empty logs | **Right by the code** (nothing bad found = exit 0). FPMIX itself is sound: 161,400 counts for 37,115 decisions. New `fp_audit.py` asks FPFREE for as many counts per decision (within 5%), no crash, all clients, all games |
| The paired scorer prints differing teams without refusing | Right; `same_teams` must equal `pairs`, and at least 494 of 504 pairs must be there, or there is no verdict |
| A one-sided request can be searched again in the external player | Right, the same in FPMIX |
| `--deep --share 0.5` online compares with the one-turn search, so FREE against MIX needs another switch | Right; needed only if FREE is admitted |
| The online limit of 12 s is cooperative; test two rooms, blocked Node, reconnect | Agreed for the test before FREE plays online |
| DEPTH: keep NOT DEPTH. A crashed simulator game is labelled 0.5 | Right by the code. How often it happened was not kept, so it stays open; all arms share the same labels |
| My running-loss explanation is plausible, not shown | Accepted |

**The proposed training experiment** (a PPO fork that gives moves below 1% an extra 5% of the tries where only one move passes 1%). Not yet. Training plays at temperature 1, not 0.5, so it already tries a 0.9% move in about 9% of the cases.
Counted on FREE's 15,012 picks below 1%: the median has 0.88% at the training temperature, 43% have at least 1%, 11% at least 5%. So about half of them really are tried rarely, which leaves the idea some ground. But whether these picks are good
against outsiders is what FPFREE asks, and FREE's own estimate of their worth is a maximum over noisy means. Order: FPFREE first, the fork only if FREE is not closed there.

**Blockers:** none for the smoke. For the full run: `fp_audit.py` on the result before the score is read.
