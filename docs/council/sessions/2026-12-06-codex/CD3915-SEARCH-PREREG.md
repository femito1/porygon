# Cooled checkpoint swap under identical Lookahead2

The newer G9q-cd3915 won its sequential raw-policy comparison against
G9q-cd2030. Its incomplete Foul Play run did not establish external gain.
Test the next competitive question directly. Does swapping to the newer
checkpoint improve play when both sides use the incumbent search settings?

Candidate A is frozen checkpoint 03920063801.pt (SHA256
bf83c296c29501c23d362a0c316e7af94b07086844f90f400f82682e67965423).
Incumbent B is frozen G9q-cd-2035.04M.pt (SHA256
de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6).
Both use all-turn Lookahead2, raw temperature 0.5, eight sampled worlds,
margin 0.0025, two expansion workers, CPU root scoring and A16 GPU leaf
scoring. The search hyperparameters are held fixed across checkpoints.
Opponent guesses use the existing benchmark implementation.

Use two simultaneous games, the existing local duplicate Showdown server
and its historical Gen 9 random teams, with two swaps per pair. The smoke
has two duplicate pairs on seed tag 8264821; its scores are excluded.
The primary comparison is 300 fresh duplicate pairs in six blocks of 50
using seed tag 8264822. Run inside the existing idle data host allocation,
with an 11-hour aggregate cap. Launch the primary only after a strict smoke
and while there is enough allocation time for the cap. Record all errors,
missing records and timing. Any incomplete block, team swap discrepancy,
client/server disagreement or search fallback rate above 2% on either side
fails the fixed-count test. Keep complete but failed run files intact.

Report candidate A's pair-mean score and ordinary 95% interval over 300
pairs. A lower bound above 50% yields VALIDATE against a wider opponent panel.
An upper bound below 50% yields KEEP the incumbent. Otherwise the comparison
is UNRESOLVED. The trial has limited precision for gains of a few points.
It is a controlled checkpoint swap under one search recipe and matchup.
Deployment and a Foul Play headline require their own independent checks.
