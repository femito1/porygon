# Keep paired policy draws aligned across forced switches

The present pairing starts each branch with the same sampling stream.
A forced replacement or retry consumes a draw in only one branch, so
later ordinary turns can lose that alignment. Compare the present rule
with independent draws keyed by original, root, replicate, side, public
turn, request type, and within-turn ordinal. Omit the intervention arm
from the draw key. Each branch receives a fresh draw for each request,
including a second request of the same type on a turn.

Use the pinned local 605M Gen 9 policy in both seats, the duplicate
Showdown build at `7b02eb39878f4b486f658a752b38c161379bd352`, 192
originals at seed 8264894, and 12 paired continuations per eligible root
for each sampling rule. Both runs generate the same unmodified
originals, screens, root orders, and simulator seeds. Continue each
comparison to the terminal game result. The engineering smoke uses
seed 8264895 and is outside the analysis.

For each eligible root, calculate the ordinary sample variance of
switch-minus-stay terminal scores across its 12 draws. The primary
measure is the ratio of mean within-root variance under request-based
pairing to mean variance under sequence pairing. Resample original
roots 2,000 times with seed 8264896 to form a paired percentile 95%
interval. Advance the new pairing for a further audit if the observed
ratio is at most 0.85 and the upper bound is below one. Otherwise the
trial leaves the efficiency gain unresolved. Report terminal effects
and elapsed CPU run times for context. The trial tests the variance of
the estimator under this controlled experiment.
