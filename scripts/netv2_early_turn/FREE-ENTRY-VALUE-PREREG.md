# Test the value estimate before and after a forced entry

Use 256 new originals at seed 8264900 on the pinned local Gen 9
Showdown simulator `7b02eb39878f4b486f658a752b38c161379bd352`.
Play the cooled 2.035B focal policy against the frozen local 605M
policy, both at raw temperature 0.5. In each original, select the
first request through turn 15 where only our side must send in a
replacement for its fainted active. Use no terminal outcome or
opponent private information in selection or inference.

Record the focal critic probability on the forced-switch request.
Draw eight legal replacements from the same frozen focal policy
and generate independent simulator and continuation seeds. Continue
all branches to a terminal result. Record the same critic's value at
the first subsequent ordinary focal request. If the game ends before
that request, use its terminal value at that point.

The post-entry estimate averages value over four draws and is scored
against the four independent terminal draws in the other half.
Swap the halves and average the two Brier scores within each root.
Score the original forced-request value against all eight terminal
draws. This balances the use of independent random panels. Report the
ordinary paired 95% interval for the Brier improvement across selected
originals, plus the counts and each absolute Brier score. Advance to
an action-ranking test if the improvement is at least 0.002 and the
lower bound is positive. This checks a critic backup under a frozen
first-person replacement policy.

Use an engineering smoke of 24 originals with four draws at seed
8264899. Keep it out of the primary and require full terminal records.
