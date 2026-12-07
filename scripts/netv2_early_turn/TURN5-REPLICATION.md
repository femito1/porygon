# Overnight replication of the turn-5 action proposal

The 100-battle exploratory pilot estimated +3.16 percentage points at turn 5
with a 95% interval from −1.62 to +7.93. Turn 5 was selected after looking at
that pilot. This replication uses a fresh draw and retains the same frozen
within-family matchup so it can test whether the turn-5 signal repeats.

Use 600 new original battles, seed 8264706, with the same two checkpoint
hashes, November simulator, revision-2 action-proposal protocol, eight paired
future simulator seeds per root, independent actor RNGs, CPU batch 32 and
three-hour hard wall cap. Keep all 600 originals and count ineligible roots.
The existing runner also records turns 10 and 15. Report those descriptively.

The single primary estimate is alternate minus sampled baseline terminal
score at turn 5, averaging each original battle's paired outcomes first.
Report the registered ordinary 95% interval over eligible originals. A lower
bound above zero supports repeatability in this specific matchup. An upper
bound below zero supports harm. Otherwise the result remains inconclusive.
Do not pool the exploratory and replication draws for the primary interval.
No policy change follows automatically, and Foul Play transfer requires its
own fixed-budget benchmark.

At the pilot variance and roughly 594 eligible originals, the projected
95% interval half-width is about 2 percentage points. This is a planning
estimate, and the observed replication interval takes precedence. Archive
every outcome or failure under the existing strict audit.
