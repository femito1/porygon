# Screen two current Gen 9 training checkpoints against the reference

Evaluate G9q at 4,920,038,043 and G9P4 at 2,800,024,455 decisions.
Both are uncooled snapshots from the live lineages. The opponent
in each panel is the same frozen cooled G9q at 2,035,041,391 used
in the external benchmarks. Use raw temperature 0.5 throughout.
The check helps decide which snapshot merits an external trial.

Use 1,024 duplicate pairs in each panel from seed 8264912 on the
local in-process Gen 9 simulator at revision `7b02eb3`. Use the
same initial team and simulator seed for each pair in both panels.
Audit exact pair sets and seeds, and require all games to finish
normally. Exclude the four-pair smoke at seed 8264911.

Report paired overall score with ordinary 95% intervals and a
97.5% interval per candidate for the two promotion screens. A
candidate merits external testing if it scores at least 52% and
the lower bound of its 97.5% interval exceeds 50%. Report early
losses before turn 25 divided by all battles, for both players,
with the paired 95% interval for their difference. Game length
serves as part of the endpoint and never determines eligibility.

| Policy | SHA-256 |
|---|---|
| G9q 4.920B | `62bf4664df3ecd458d5a964a95db853bf43b5921f34802e8bb04dcd9d68a50c3` |
| G9P4 2.800B | `8dc320978278734ab9bc1ee98fbfec95660c7e5abbb29b9c1498683f1981ffa7` |
| G9q cooled 2.035B | `de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6` |
