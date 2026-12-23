# SIGHT: result (look 2 scored once, 2026-12-23)

**PASS.** A network that sees its own Pokemon's Tera types is stronger than its blind twin, raw. By the rule this does not put it online: the live search already knows the types, so it is tested with the search next.

## Numbers (40,000 duplicate pairs each, 0 void games, raw networks at temperature 0.5)
| contrast | result, 95% interval | the rule needed |
|---|---|---|
| 2a: SIGHT vs BLIND, both +300M and cooled 5M | **52.07 [51.75, 52.39]** | lower end above 50.63 (the drift between two blind runs): yes |
| 2b: SIGHT vs G9P4 at 3.290B | 54.73 [54.41, 55.05] | |
| 2b: BLIND vs G9P4 at 3.290B, same teams | 52.84 [52.52, 53.16] | |
| 2b: SIGHT - BLIND, paired by team | **+1.89 [+1.44, +2.33]** | lower end above 0: yes |

Look 1, at +64M and uncooled, was 51.46 [51.14, 51.78]. The two looks met different blind networks, so this is not a growth curve.

Networks: SIGHT `sight-cd.pt` (5,690,085,843 steps, sha 7969697382c42b9d), BLIND `blind-cd.pt` (5,690,066,891, sha ec449be5143e27a0), G9P4 `g9p4.pt` (3,290,021,680, sha b585f6a0914aa997). Seed base 9122002.

## What it does not show
- **One training run.** The intervals cover games and teams, not the luck of training. The margin over the drift seen between two blind runs (0.63) is about 1.4 points; that drift was measured once.
- The arms differ in more than sight: BLIND-300 is the main run, on another card with 28 simulator workers instead of 8 (PREREG.md, Arms).
- **Nothing about the bot with its search.** RARE's raw gain of 2 points was not found again with the search (rare-search-01), so a raw gain must be shown again there.

## Next
Search with SIGHT against search with BLIND, under its own rule, fixed before any game.

## Raw against P3 (registered diagnostic of SEARCH-PREREG.md, read 2026-12-23, no rule)
Sight 75.71 ± 0.40, blind 74.62 ± 0.41; paired **+1.08 ± 0.56** (20,000 pairs each, no void game, seed 8291000). The raw gain is there against P3 as well, but smaller than the +1.89 ± 0.44 against G9P4. P3 was in the training pool of both networks.
