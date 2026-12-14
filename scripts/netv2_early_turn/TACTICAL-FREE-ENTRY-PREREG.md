# A first-person rule for sending in the replacement

The matched-replacement pilot found that staying may help on average,
with an interval spanning zero. Test whether the same pre-action view
can pick the subset where switching immediately improves terminal score.

Use the same first eligible low-HP request among turns 5, 10 and 15,
raw sampled non-Tera move, highest-logit legal switch, two intervention
arms and paired continuation procedure from the
[terminal pilot](FREE-ENTRY-TERMINAL-PREREG.md). At the eligible request,
log the fourteen fixed features in `free_entry_features.py` before
sampling either branch. The features include health, the raw policy
logit gap, incoming damage and speed, the candidate's offensive
pressure, and entry hazards. Use the frozen v2 damage features on the
focal observation. Incoming attacks with a move-presence estimate
at least 0.5 enter the screen. The maximum threat combines estimated
KO roll, hit chance, and priority or equal-priority speed. It is a
screening feature rather than a calibrated probability of the
opponent's order.

| Cohort | Original games | Seed | Frozen opponent |
|---|---:|---:|---|
| Train | 512 | 8264887 | Continuing G9q at 3,935,015,913 |
| Primary | 640 | 8264888 | Continuing G9q at 3,935,015,913 |
| Checkpoint shift | 512 | 8264889 | Cooled G9q at 1,355.04M |

Keep the cooled 2,035,041,391-decision focal checkpoint and the November
Showdown build fixed. Play eight paired continuations per eligible
original. Include all originals in evaluation and assign zero gain
when the rule keeps the stay arm or no request qualifies.

Fit one ridge regression to the mean switch-minus-stay terminal score
at each training root. Center and scale using training data with a
minimum feature scale of 0.10. Use an unpenalized intercept and penalty
24 on the standardized coefficients. Freeze the fitted rule, which
switches if its predicted advantage is at least 0.04. Verify the
paired opponent order, action and simulator seeds on every completed
trajectory. Both holdouts score the fixed training fit.

The registered effect is the ridge rule versus staying on the full
primary sample, with an ordinary paired 95% interval across originals.
Advance to independent external testing if the estimate is at least
+0.50 points, its lower bound is positive, and the shift estimate is
positive. Stop if the primary upper bound is below +0.50. Otherwise the
test is unresolved. Use the shift as a check on opponent-checkpoint
sensitivity.

Report, descriptively, always switching on eligible roots and a
mechanics-only rule that requires a threat score of at least 0.75,
expected incoming damage on the replacement of at most 0.30 of its
maximum HP, a replacement KO-roll estimate of at most 1/16, and zero
own-side hazards. Report the expected gain of switching at uniformly
chosen eligible roots at each rule's switch count. This controls for
the possibility that switch frequency explains the result. None of
these extra readouts selects a rule for advancement.

An engineering smoke uses 32 originals, four draws and seed 8264890.
Require full traces and at least one use of the planned replacement.
Run on four existing CPU cores with a four-hour cap. Keep smoke
outcomes out of the fit and verdict.
