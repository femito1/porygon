# VALUEFIT2, 2026-12-15: STOPPED before the match

Registered in `scripts/netv2_ledger/VALUEFIT2-PREREG.md`. Question: does a critic trained on the outcomes of search games make the one-turn search stronger?

**Outcome under the rule: STOPPED.** Neither critic changes at least 5% of the search's decisions, so no match was played.

| critic trained on 10,000 pairs of search games | searched decisions probed | changed |
|---|---|---|
| value head only | 20,762 | 1.88% |
| full copy of the network | 20,762 | 1.81% |

What this says: these two recipes leave the search's choices nearly as they were. It is not evidence that a search-trained critic is weaker or equal.

**Why (diagnostics on about 2,000 held-out pairs, 118,612 positions).** The critics did learn. Log loss fell from 0.4789 to 0.4751 for the full copy, a gain of 0.0038
[0.0015, 0.0064]. A two-parameter recalibration of the original critic already gains 0.0033 [0.0007, 0.0059], and the full copy adds only 0.0006 [0.0000, 0.0012] to that. The
main lesson of the search games was "the searching side wins more often than you think". That moves all sibling moves together and hardly reorders them.

**By-product: the size of the search gain** (descriptive). On the 10,000 new pairs of the training set, the live training network at 4.970B steps (sha256 8e110c66…, not
the cooled 4.960B network we deploy) with search scored **58.34 [57.72, 58.97]** against the same network without it. The raw-against-raw control on the same teams scored 49.91 [49.28, 50.54]. This agrees with the earlier 59.34 [57.55, 61.12] on 1,280 pairs and is
much more precise.

**Incident.** A test of the pkmn.bot client paused five probe workers on gpuvm33 from about 19:28 to 20:06 UTC, because it matched process names too broadly. They were resumed and
finished. Their work does not depend on time, all 64 shards passed their check and none failed, so the result is not affected. The pattern is fixed.

Evidence: `evidence/vf2/`.

Correction, 2026-12-15 22:00Z: the first version of this note called the network of the by-product "cooled 4.960B". The test ran on live 4.970B, as registered.
