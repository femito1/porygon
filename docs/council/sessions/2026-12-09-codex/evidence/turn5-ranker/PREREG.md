# Turn-five first-person action ranker

The preceding continuation experiment measured +2.47 percentage points of
turn-five headroom with privileged action selection. This trial measures how
much a small ranker can recover from the focal player's own observation.

| Cohort | Seed | Original battles | Frozen opposing checkpoint |
|---|---:|---:|---|
| Train | 8264850 | 256 | G9q at 3,935,015,913 decisions |
| Primary holdout | 8264851 | 384 | G9q at 3,935,015,913 decisions |
| Opponent shift | 8264852 | 384 | G9q cooldown at 1,355,036,714 decisions |

Use focal G9q cooldown at 2,035,041,391 decisions and the same pinned
November simulator, temperature, sampling, candidate families, and terminal
outcome rules as the headroom experiment. Each root gets eight paired
replicates. Preserve simulator handling of a confirmed trap. Use CPU batch 32
and four cores in the existing allocation with a four-hour cap.

The features are the focal policy's relative logit, action type, and public
active HP and boosts with action-specific interactions. The focal player can
also use its own switch target HP. Fit one fixed ridge regression on paired
terminal score differences versus sampled raw. Weight contrasted training
roots equally, set the ridge penalty to 4, and pick the largest predicted
gain from the fixed candidate list, ties favoring the earliest candidate.
The chooser cannot see continuation outcomes or use opponent-order logs.

Score the ranker on all held-out originals, with zero contrast when there is
no eligible choice. Compare it with the raw draw and the highest-logit
candidate, using an ordinary 95% interval across original battles. Advance to
a full-game trial if the primary ranker gain over raw is at least 1 point with
a positive lower bound, the mean over greedy is positive, and the mean over
raw on the opponent-shift cohort is nonnegative. If the upper bound over raw
on the primary cohort is below 1 point, stop this ranker. All other results
are inconclusive under this design. The second checkpoint is in the G9q family.
PSBot and Foul Play are reserved for a later external opponent comparison.

Use two original games with two replicates at seeds 8264847, 8264848 and
8264849 for the three engineering smoke cohorts. Exclude all smoke outcomes
from model fitting and efficacy reporting. Archive full cohort logs and the
fitted coefficients.
