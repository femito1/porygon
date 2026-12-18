# BLIND: our network dismisses moves that are better (2026-12-18). REAL

Rule: `scripts/netv2_blind/PREREG.md` (registered before any run, reviewed by Codex: audits/R60-blind.md). Code and data: cluster `council/blind-20261217`, run 2026-12-17 22:30Z to 2026-12-18 ~02:40Z on the A16 of gpuvm36.

999 recorded arena games, 2,998 positions tried (ordinary move requests with at least two legal actions, up to 3 per game): 2,972 ok, 25 with too few worlds, 1 without answers (0.9% failed, the limit is 10%).
Positions with a single legal choice are drawn again (written down as "no choice", not counted).

FREE's pick minus what MIX plays there, in hundredths of a win, 95% intervals over games:

| positions | share | first run (chooses) | second run (judges) | to the end, no critic |
|---|---|---|---|---|
| all | 100% | +1.05 [+0.96, +1.15] | +0.63 [+0.53, +0.73] | |
| **blind** (FREE's pick has prior < 1%) | 30.6% | +3.19 [+2.93, +3.46] | **+1.97 [+1.67, +2.29]** | **+1.86 [+1.35, +2.35]** (908) |
| not blind | 69.4% | +0.11 [+0.09, +0.13] | +0.04 [+0.01, +0.07] | too few |
| blind, MIX searches | 10.8% | +2.78 | +1.92 [+1.44, +2.45] | +1.59 [+0.73, +2.49] |
| blind, MIX would not search | 19.8% | +3.42 | +1.99 [+1.61, +2.40] | +2.01 [+1.42, +2.59] |
| blind switch | 10.9% | +3.43 | +2.22 [+1.68, +2.80] | +2.11 [+1.20, +3.00] |
| blind move | 15.4% | +2.75 | +1.43 [+1.05, +1.81] | +1.23 [+0.59, +1.85] |
| blind Tera | 4.2% | +4.22 | +3.28 [+2.30, +4.36] | +3.50 [+2.01, +5.08] |

**Verdict by the rule: REAL** (checked against Codex's objection in audits/R61-blind-fork.md: where MIX does not search, the run to the end used its top move, 99.78% of the prior, not the mixture; the difference is at most 0.22 hundredths). The second run's lower bound on blind picks (+1.67) is above +1, and the lower bound to the end (+1.35) is above 0.
So a fork of training that makes the network try the moves it dismisses is designed next, Codex first.

- About 40% of the first run's lead on blind picks is the luck of choosing the best of many noisy means (+3.19 falls to +1.97 with fresh worlds). The rest stays, and playing to the end without the critic gives the same size (+1.86).
- The gain is in all kinds of move, also where MIX does search (there the 1% cut, not the lack of search, hides the move). Tera is the largest per position, switches next.
- In 30% of decisions, one blind pick is worth about 2 hundredths of a win. That is a measurement per decision, not a prediction for whole games.

**What it cannot show** (as registered): the same network plays on in every run, in worlds built by the same importer, and the simulated opponent is half our network and half P4.
A bias they share looks real here. Games decide that: FPFREE (running, against Foul Play), TRIAL 2 on the arena, and the fork's own match.
