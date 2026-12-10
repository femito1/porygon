# Turn-five ranker result

**Inconclusive under the registered gate.** The fixed ridge ranker did
not clear the threshold for a full-game trial. Its holdout advantage over
the raw policy was +0.42 percentage points against the training opponent
checkpoint and −0.10 against the older G9q checkpoint.

| Opponent | Ranker over raw | Greedy over raw | Ranker over greedy |
| --- | ---: | ---: | ---: |
| G9q 3,935M | +0.42 [−0.48, +1.32] | +0.20 [−0.52, +0.91] | +0.23 [−0.41, +0.87] |
| G9q cooldown 1,355M | −0.10 [−1.07, +0.88] | −0.23 [−1.06, +0.60] | +0.13 [−0.46, +0.72] |

All entries are percentage point differences in paired terminal score, with
ordinary 95% intervals across the 384 original battles in each holdout. The
model was fitted on 256 separate originals. The three cohorts produced
7,904, 11,800, and 11,816 terminal continuations respectively. Both holdout
opponents are G9q checkpoints. The result applies to these features, this
candidate menu, and one intervention at turn five. The original diagnostic
headroom used privileged per-root continuation results to select actions.

## Incident and verification

Three of 11,800 primary continuations initially failed. When Ditto transformed
into Reuniclus, Showdown's name lookup could match the active Ditto first even
though the selected action was the bench Reuniclus. The simulator host now
retries that specific rejection with the intended bench slot from the
player's own request. The original failed cohort remains archived.

The recovery reproduced the original battle and root records plus all 29
successful continuations from that root exactly. The three replacements
retained each registered seed and both root orders. The older-opponent
holdout then ran on its original seed with the repaired host. The local
recovery produced the same merged bytes as the cluster, and both local
refitting and an independent recount reproduced the holdout comparisons.
As a post hoc sensitivity check, all 27 possible win, tie, and loss
assignments for the three failed trajectories preserve the primary
ranker-over-raw estimate. At that root the fitted ranker selected the raw
action.

The experiment and repair are pinned to `8c28eee` and `6364bad`. The
[registered design](../../../../scripts/netv2_early_turn/TURN5-RANKER-PREREG.md)
and [recovery protocol](../../../../scripts/netv2_early_turn/TURN5-RANKER-RECOVERY.md)
describe the decision rule. [Evidence](evidence/turn5-ranker) includes the
original and recovered trajectories, verdict, recount, and code hashes.
The job ran on four CPU cores within allocation `1574525`.
