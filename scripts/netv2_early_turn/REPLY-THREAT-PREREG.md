# Independent check of reply-weighted knockout threat

Use the fresh 64-pair Foul Play replication at tag 8264893 as the
holdout. The original registered maximum-threat versus HP comparison
keeps its own decision rule. This protocol fixes a separate comparison
before reviewing any holdout outcomes.

At each accepted ordinary non-Tera move through turn 15, run the
frozen cooled 2.035B model's auxiliary opponent-order head on the
focal observation. Weight the KO-before-action estimate of each move
by its predicted order probability. Switch and status orders have
zero direct-knockout mass. For the Tera extension, score the four
most probable nonzero opposing Tera types from the focal belief, and
weight each simulated risk by its type probability and the head's
Tera-order mass. The remaining type probability uses the ordinary
damage estimate. No checkpoint parameter or threshold is fitted
using this replay corpus.

The added comparison is the full reply-and-Tera estimate versus the
existing maximum plausible attack score. Calculate the difference in
ROC AUC and a paired 2,000-resample percentile interval over mirrored
team pairs, with seed 8264898. Treat an AUC gain of at least 0.02 and
a positive lower bound as support for the ranking improvement.
Report AUC and Brier score for the reply-only estimate as well.
Report the paired Brier improvement from adding the Tera mixture to
the reply-only estimate. These checks concern knockout prediction.
