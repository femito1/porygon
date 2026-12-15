# Results of 2026-12-15: search against Foul Play, WORLDS, NOISE, VALUEFIT

## 1. Honest one-turn search against Foul Play (FP-HONEST-PREREG.md): SEARCH PAYS

Same network (cooled 4.960B), same 504 team pairs (all 504 team sets identical), Foul Play at a fixed 200,000 iterations:

| arm | score |
|---|---|
| with search | **66.57 [64.08, 69.06]** |
| raw network | 61.01 [58.17, 63.85] |
| paired gain | **+5.56 [+1.98, +9.13]** |

The rule (at least +3, lower bound above 0) is met. `fp_verdict.py arm` found no problem in either arm: 1,008 games each, client and server agree,
iteration check passed. The search changed 5,655 of 17,112 searched decisions (36,422 decisions in all). 96 decisions fell back, either to the raw network's
action or, on a crash, to a random legal move. This version of the player does not tell the two apart.

Two of the search arm's wins (battles 28432 and 28492, 377 s and 438 s) are flagged as suspected Foul Play stalls. Counting both as losses leaves
**+5.36 [+1.77, +8.95]**, so the rule is still met. The raw and reference arms' older client did not log turn times, so stalls there cannot be flagged. The
estimated gain would increase if a raw-arm win were also flipped to a loss.

The deployment lane passed no candidate only because its reference arm was void (463 complete pairs, 480 required). Exploratory, on those 463
pairs: cooled 4.960B minus the deployed 2.035B network +4.10 [+0.02, +8.18].

## 2. WORLDS (640 new pairs): both OPEN, neither shows a gain

BASE 59.69 [57.18, 62.20]. MINREP − BASE +0.23 [−1.93, +2.40]. W64 − BASE −0.62 [−3.12, +1.87]. Both upper bounds are above +1.5, so neither is
dropped by the rule, but there is no reason to pay for four times the worlds.

**Correction: the search is worth about +9 points against the raw network, not +13.** The first measurement (63.44 on 160 pairs) was high. The two later
panels, 1,280 new pairs, gave 59.69 and 58.98 (ORIG below, which has small code fixes), pooled 59.34 [57.55, 61.12].

## 3. NOISE: RELIABLE

Two independent labellings of the same 4,966 roots: advantage correlation **0.885 [0.871, 0.897]**, all roots matched. The labels were mostly signal, so the
DISTILL null cannot be put down to label noise (its registered verdict stays OPEN). The targets were still not exact: the best move agrees in 77% of roots, and
the two targets at β 0.02 are 0.53 as far apart as a target is from the prior.

## 4. VALUEFIT: OPEN, and the idea was NOT tested

FITS − ORIG 0.00 [0.00, 0.00]; FITS − FITR −0.62 [−3.07, +1.82]. The zero is an artefact. Training on the search games raised held-out log loss from
the first epoch (0.4893 → 0.4927), so the registered "keep the best held-out epoch" kept epoch 0, and `fits.pt` is the original network with no changed tensor.
FITR did change (epoch 2), and its difference from ORIG is within noise. What was learned: this recipe (Adam 1e-4 on about 19,000 rows) overfits at once and does
not improve the critic. Whether a critic trained on search outcomes helps is still unknown. Design faults, missed by Claude and by Codex's audits: no rule
for "the fit kept epoch 0", and a learning rate never checked at this data size. The observation dumps were in scratch and were deleted at the end, so a
repeat must regenerate them.
