# MAIN7085: does the main training's next network beat the one online? Registration

Written 2026-12-30, before any game; fixed by the commit that adds this file. The question, the size and the rule are Codex astra's (docs/council/astra-20261227/DECISION-2.md, section 2).

## Question

The main training sees its own Tera types since 6,785.6M decisions. Is its network 300M decisions later, cooled, stronger with the live search than SIGHT, the network that plays on pkmn.bot?

## The two networks

- **Incumbent:** SIGHT, `7969697382c42b9d`.
- **Challenger:** the first regular checkpoint of G9q at or above 7,085.69M decisions (about 7,090M), kept separately as soon as it appears; a copy is cooled for 5M decisions as SIGHT was (`netv2_sight/run_sight.sh`: learning rate on a cosine down to a tenth, entropy floor 0.35, with its optimizer, average weights and opponents). The main training goes on meanwhile and is not touched.

If that checkpoint cannot be used (damaged, or a guard of the training has tripped), the next regular one takes its place, chosen before any of its games.

## What is played

- 3,000 duplicate pairs against P3 (human-trained) and 3,000 against G9P4 at 3.290B, for each network. Both opponents search with depth 4.
- Both arms: the live search (64 worlds, eight turns, mean of the eight values, opponents' replies mixed from two networks), COUNTER's option off, and the same program: the live bot's code with the corrected weight steps (e7b0d3d2).
- 375 shards of 8 pairs for each opponent, seeds 8451000 to 8451374 (P3) and 8451500 to 8451874 (G9P4), used nowhere before; the same teams for both networks.
- The incumbent's games are played first, on dove01 and dove02, the challenger's when it is cooled. Nobody opens a score before all shards of both are there; the scorer refuses.

Before the first game: two finished shards of SIGHT's search test are played again with this program and the correction switched off (every record has to be the same), and one shard with this program and with the live bot's own source (again the same).

## Rule

D: challenger minus incumbent in points of winning chance: the paired difference of each duplicate pair, the mean of the two opponents' means; the standard error from the variance of the pairs within each opponent (as in netv2_twin). One score.

- **ADVANCE** if D − 1.96 SE > 0 and neither opponent's estimate is below −0.5.
- **RETAIN** otherwise: SIGHT stays, the main training goes on. No extension of this test.

ADVANCE earns the check for harm against Foul Play (504 pairs an arm at 200,000 iterations, go on if the difference is at least −2.5) and then a randomised trial in the arena. It does not put the network online by itself.

Expected half-width about 1.1 points (from SIGHT's search test); Codex expects +0.5 to +1.5 points with low confidence.

## The incumbent's games are used three times

The same 6,000 pairs are also the incumbent's half of two later comparisons: the searched match of the Tera inputs (if TERAMATCH says ADVANCE) and six turns with 80 worlds. Both are registered in this folder before any of these scores is opened. The three verdicts share these games and are therefore not independent of each other; each has its own rule and none is corrected for the others.

## Repairs

A shard with an error is played again whole. A shard that keeps failing stops the test instead of being left out.

## Note of 2026-12-30, 02:52Z (no score opened, no checkpoint due yet)

The program that keeps the challenger's checkpoint had stopped looking: with no file above seven billion yet, bash left its loop at the unmatched file pattern and went on to the cooldown's wait, so it would never have kept anything (found by Codex astra). Corrected, tested with an empty folder, started again at 02:52Z. The rule for the checkpoint is unchanged: the first regular one at or above 7,085.69M. Later the same night the main training may start again with faster code for the old opponents (the same calculations, `docs/council/astra-20261227/DECISION-5.md`); the cooldown keeps the old code.
