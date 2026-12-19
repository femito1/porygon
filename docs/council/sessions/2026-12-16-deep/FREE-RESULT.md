# FREE: our search was held back by our own network's first impression (2026-12-17). PASS

Rule: `scripts/netv2_ledger/FREE-PREREG.md` (amended before any finished shard: FREE alone, 95%). 1,000 seat-swapped pairs per arm against the human-trained P3 with a 4-turn search, all complete, no errors.

| our search | score | minus MIX |
|---|---|---|
| MIX: only moves the network gives at least 1%, plus 0.01 x log(prior) | 62.70 [60.78, 64.62] | |
| **FREE: every legal move, the playouts alone choose** | **67.45 [65.52, 69.38]** | **+4.75 [2.03, 7.47]** |

- 26.0% of FREE's searched choices had a prior below 1%. It searched 28.9 decisions a game (MIX 15.8, which skips a decision when only one move passes 1%) and changed 13.1 (5.0).
- Corrected 2026-12-17 (audits/R58-free.md): I first wrote that MIX could never have played these moves. That holds only where MIX searches. Where a single move passes 1% MIX plays a sample of the network's policy, and so a move at 0.9%
  in 0.9% of the cases. Removing the cut therefore does two things, and the +4.75 measures both together. In FREE's own games, per game:

  | decisions | searched | changed | picks below 1% |
  |---|---|---|---|
  | MIX would search them too | 13.77 | 8.14 | 2.57 |
  | MIX would skip them (one move above 1%) | 15.09 | 4.95 | 4.94 |

  Two thirds of the picks below 1% come from decisions at which MIX does not search at all. These are counts, not causes: how much of the gain belongs to each part is open.
- The user's question ("strip any and all assumptions from our search?") found this one. The assumption that the opponent plays like us was the first (+2.65), this is its mirror image.

**Limits.** One opponent, a human-trained network that is a relative of P4, which plays half of the simulated opponents; that favours every arm here, perhaps FREE more. WIDE was dropped, so it is open whether the 1% or the prior
term did the harm. MIX's earlier +2.65 did not show against Foul Play (+0.00 [-3.74, 3.74]), so this may not carry over either. Next by the rule: Foul Play, 504 pairs (FPFREE), then a live trial.

Operations: the first scoring on the cluster said "72 of 1000 pairs, NO VERDICT", because the copy of the scorer there predates the amendment and still asked for the dropped arm WIDE. The scorer committed on 2026-12-16 (d416ae9) gave the
result above.

## Registered replay against Foul Play · 2026-12-19

**Decision.** Retain MIX and close this FREE configuration under the registered rule. FREE scored **3.77 percentage points below MIX**, with a paired 95% interval from **−7.44 to −0.10**. The replay matched both arms on 504 seat-swapped pairs, for 1,008 games per arm. A tie counted as half a win. [Preregistration](../../../../scripts/netv2_ledger/FREE-PREREG.md)

| Replay job | Pairs | FREE minus MIX | FREE decisions cut short | FREE raw fallback | MIX raw fallback |
|---|---:|---:|---:|---:|---:|
| One, FREE first | 252 | −2.78 pp | 1.40% | 0.53% | 0.19% |
| Two, MIX first | 252 | −4.76 pp | 0.49% | 0.46% | 0.13% |
| Pooled | 504 | −3.77 pp | | | |

FREE scored 67.26% (95% interval half-width 2.63 pp) and MIX scored 71.03% (2.65 pp). All four arms passed the audit. Neither job logged a crashed, killed or skipped decision, or a decision without the clock. MIX had zero cut-short decisions. Foul Play had four off-board losses across the replay, two in FREE's first job and two in MIX's second job. Our side had zero.

The paired result applies to Foul Play at 200,000 iterations and the registered clock and search settings. The earlier +4.75-point result used a different opponent and search setup. The replay changed the 1% cutoff and the prior bonus together, so it cannot estimate their separate effects. The upper confidence bound cleared the decision threshold by only 0.10 points.

The frozen scorer ran once after both jobs reported `COMPLETE`. Its output is in `council/fpreplay4-20261218/RESULT.txt` on the cluster. Both jobs matched registration hash `d0792289deada1d050dcbd98ac4413a28319754db0b4a7fd34ab86e6f233348f` at start and finish.
