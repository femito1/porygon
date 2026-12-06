# Early-turn paired continuations in gen9 random battles

Register before collecting seed 8264703. This exploratory within-family pilot measures
what happens when we substitute a preselected alternative action at an early public
turn. Its results apply to the frozen policies and sampled states in this experiment.

Use the uncooled G9q checkpoint at 3,935,015,913 decisions as focal player p1
(SHA256 ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3)
and cooled G9q-cd2030 checkpoint 02035041391 as p2
(SHA256 de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6).
Both run raw policies at temperature 0.5. Pin the November simulator and runtime-build
manifest from the matched Tera experiment and the shared v2 modules from main8755af2.
Record the exact pilot source hashes and the runtime configuration. Use CPU, two
threads, at most 32 active games in a batch and a three-hour wall-clock cap.

Play original games numbered 0 through 99. Derive seeds by the runner's frozen
SeedSequence namespaces. Keep the first joint normal-move request at each of the
public turns 5, 10 and 15 before either player submits a choice. Record that root
and the sampled original choices before either original or branch outcome. Compare
the focal baseline sample with the highest-logit different action from its own
legal mask, breaking ties by ascending action index. The opponent's root choice
is shared by the two arms. Each eligible root gets eight full continuation pairs,
using the same future simulator seed per pair and independently seeded policy
samplers per branch and side. Retain every scheduled result as well as reports
of missing roots, games ending early and roots with only one legal action.

Stop a trajectory at 2,000 decision rounds and record any truncation. A crash,
truncation, simulator rejection of a forced root choice, or missing trajectory
makes the fixed pilot incomplete. For ordinary policy decisions, allow the
updated request after a simulator rejection and retry at most three times per
side. Preserve failures and do not replace original games or reroll seeds.
Separate engineering checks use seeds 8264701 and 8264702, excluded from the pilot.

The descriptive outcome is alternate minus baseline terminal score, ties 0.5.
Within each turn, average the eight differences within an original battle before
calculating the across-battle mean and descriptive normal 95% interval. Report
the 100 original games as denominator, with eligible counts and missing reasons.
The three turn estimates share original games. Treat them as exploratory rather
than independent significance tests. The simulator uses a sampled hidden world
to play out consequences. Policy inputs come from each side's own client tracker
and exclude the full state, opposing request and auxiliary target labels. This
contrast does not measure optimal-action regret or the Foul Play-specific gap.
