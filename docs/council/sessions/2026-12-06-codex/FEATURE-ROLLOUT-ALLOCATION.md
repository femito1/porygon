# Allocate terminal draws where a paired estimate is most variable

Test whether pre-action state features can reduce the cost of estimating
the mean effect of switching early. Use the archived tactical free-entry
cohorts. Fit ridge regression only on the training cohort, with the
same scaling and penalty used for the switch fit. Predict variance of
the eight paired outcome differences at a root. Clip predictions to
[0.02, 1]. The larger prediction is the more uncertain paired estimate.

For each untouched variance panel, compare four paired draws per
root with an allocation using the same total count. Give each root
two draws. Allocate each additional draw to the root with the largest
predicted variance reduction and cap it at eight. This allocation
uses first-person features fixed before root decisions. Estimate the
variance at each held-out root using all eight existing draws. The
quality endpoint is the within-root variance ratio. Also estimate
the total variance ratio after allowing for between-root variation
and the estimated ratio of simulated continuation turns.

Use 2,000 eligible-root bootstrap resamples per cohort, recomputing
the draw allocation for each sample while keeping the fit fixed.
Use seeds 8264913 for primary and 8264914 for shift. The allocation
advances to a prospective test if primary within-root variance falls
by at least 10%, its 95% upper bound is below 1, the shift point
estimate improves, and primary simulated turns rise by no more
than 2%. Terminal efficacy of the switch rule was already published.
This analysis addresses the variance of future paired trials.

[Tactical experiment](TACTICAL-FREE-ENTRY-20261214.md)

## Result

Keep a fixed draw count in this design. Feature-based reallocation
gave a primary within-root variance ratio of **1.012** [0.996, 1.026]
and a shift ratio of **1.015** [1.003, 1.025]. Primary estimated
total variance was **1.008** [0.998, 1.018] and simulated-turn cost
was **1.007** [0.999, 1.015]. The primary spent 748 paired draws
under either allocation. The learned assignment moved one draw from
18 roots to 18 others. A second run reproduced the result exactly.

The test provides no basis for changing the simulator budget. Its
variance model used the 14 pre-action tactical features from the
switch experiment and the observed variation among eight draws
per root. The bootstrap intervals resample eligible roots conditional
on the observed number of eligible roots. The cost measure uses
simulated turns as a proxy for time.

[Variance and cost ratios](evidence/feature-rollout-allocation-20261214.json)
