# SIGHT with the search: result (scored once, 2026-12-25 00:24Z)

**BETTER THAN LIVE, and better than its blind twin** (the rule's names: BETTER THAN LIVE, SIGHT ITSELF HELPS THE SEARCH). By the rule this sends the sighted network to a check for harm against Foul Play and then to a randomised trial in the arena. It is not put online by this test alone.

## Numbers (6,000 duplicate pairs an arm, all 2,250 shards, both sides searching)
| | all | against P3 (human-trained) | against G (G9P4 at 3.290B) |
|---|---|---|---|
| sight | 57.66 ± 0.81 | 61.23 | 54.08 |
| blind | 56.53 ± 0.81 | 61.02 | 52.03 |
| live | 56.17 ± 0.82 | 60.93 | 51.42 |
| **1. sight − live** | **+1.48 [+0.35, +2.61]** | +0.30 ± 1.58 | +2.67 ± 1.61 |
| **2. sight − blind** | **+1.13 [+0.04, +2.23]** | +0.22 ± 1.52 | +2.05 ± 1.58 |

95% intervals, each opponent with weight one half. The rule (SEARCH-PREREG.md) needed a lower end above 0 for each question, the second only after the first: yes and yes. A game has about 15 to 16 searched decisions, of which about 5 are changed by the search, in all arms alike.

## How to read it
- This is the first change of network that wins with the search. RARE's raw gain of 2 points did not (+0.11).
- **The gain is seen against G only.** Against P3 it is +0.30 ± 1.58, which neither shows nor excludes a gain. The difference between the two opponents (2.4 ± 2.3 for question 1) only just clears the noise and was no question of the rule. G shares its origin (P4) with half of the simulated opponents, and it is our own kind of network, so the arena may see less.
- The second yes is a narrow one: its lower end is +0.04.
- Raw against P3 (registered diagnostic, no rule): sight − blind +1.08 ± 0.56, 20,000 pairs.
- One training run of each kind: the intervals cover the games, not the luck of training. The live network is also 0.73 billion steps younger; question 2 is without that difference, but the twins were trained on different cards with different numbers of simulator workers (PREREG.md, Arms). So the sighted checkpoint wins with the search; that sight alone is the reason is likely, not proven (pointed out by Codex).

## The check for harm against Foul Play: passed (scored once, 2026-12-25 16:13Z)
504 pairs an arm at 200,000 iterations, the same teams for both, seeds 8295000 and 8295010 (SEARCH-PREREG.md, "Added 2026-12-24"; `scripts/netv2_harm/`):

| | against Foul Play |
|---|---|
| sight | 67.16 ± 2.74 |
| live | 67.16 ± 2.76 |
| **sight − live** | **+0.00 ± 3.83** |

The rule asked for at least −2.5: **on to the arena trial.** All four blocks were fit (0 crashes, 0.00% of the searches cut short, 0.32 to 0.48% of the decisions the network's own for want of worlds). The check shows no harm of the size it can see; it does not show the gain of the main test either, and could not have: ± 3.83 is wider than +1.48.

## Next
TRIAL 3 on pkmn.bot (`scripts/pkmnbot/TRIAL3-PREREG.md`): sight against live, 3,000 rated battles.

Files: cluster `council/sightsearch-20261223/{VERDICT.txt,sight,blind,live}`; scorer `search_score.py` (sha 2582c5340d329273), run once.
