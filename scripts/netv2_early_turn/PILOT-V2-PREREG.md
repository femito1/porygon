# Early-turn pilot 2 with a corrected-request branch

The first registered run at seed 8264703 finished 100 originals and attempted
all 4,704 scheduled continuations. One proposed switch was rejected at game 68,
turn 10, in all eight alternate continuations. Under its registered rules the
run failed and yields no score estimate. Preserve it and its original protocol.

Use fresh seed 8264704. Retain the first protocol's model/build hashes, 100
original games, selected turns 5/10/15, eight paired continuations, CPU batch
of 32 and three-hour wall cap. Recheck the inputs before collection.

The intervention is now a proposed action followed by the frozen policy.
If a proposed root switch receives Showdown's hidden trapping rejection and
the same player's corrected request confirms trapping, continue from that
request with the frozen policy and that trajectory's existing actor RNG.
Keep any already accepted opponent choice committed. If both sides have a
corrected request, each actor sees only its own. Preserve the branch and its
terminal score in its original arm and count all root trapping rejections.
Any other forced root rejection, truncation, crash or missing trajectory
still fails the audit. The ordinary continuation retry rule is unchanged.

Estimate the difference between these two action proposals in the actual
client protocol. A rejected proposal can reveal a restriction and trigger
a second legal decision. This protocol estimates that proposal's outcome,
rather than the outcome of an impossible forced switch. The earlier fault
case is a regression test and does not contribute to the new seed's estimates.
