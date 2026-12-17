# FREE: our search was held back by our own network's first impression (2026-12-17). PASS

Rule: `scripts/netv2_ledger/FREE-PREREG.md` (amended before any finished shard: FREE alone, 95%). 1,000 seat-swapped pairs per arm against the human-trained P3 with a 4-turn search, all complete, no errors.

| our search | score | minus MIX |
|---|---|---|
| MIX: only moves the network gives at least 1%, plus 0.01 x log(prior) | 62.70 [60.78, 64.62] | |
| **FREE: every legal move, the playouts alone choose** | **67.45 [65.52, 69.38]** | **+4.75 [2.03, 7.47]** |

- 26.0% of FREE's searched choices had a prior below 1%: MIX could never have played them. It searched 28.9 decisions a game (MIX 15.8, which skips a decision when only one move passes 1%) and changed 13.1 (5.0).
- The user's question ("strip any and all assumptions from our search?") found this one. The assumption that the opponent plays like us was the first (+2.65), this is its mirror image.

**Limits.** One opponent, a human-trained network that is a relative of P4, which plays half of the simulated opponents; that favours every arm here, perhaps FREE more. WIDE was dropped, so it is open whether the 1% or the prior
term did the harm. MIX's earlier +2.65 did not show against Foul Play (+0.00 [-3.74, 3.74]), so this may not carry over either. Next by the rule: Foul Play, 504 pairs (FPFREE), then a live trial.

Operations: the first scoring on the cluster said "72 of 1000 pairs, NO VERDICT", because the copy of the scorer there predates the amendment and still asked for the dropped arm WIDE. The scorer committed on 2026-12-16 (d416ae9) gave the
result above.
