# Turn-5 Lookahead2 action proposals

The fixed Foul Play test found a +0.70-point difference for Lookahead2
through turn 15, with a 95% interval of −2.20 to +3.60 points. The earlier
turn-5 replication compared an alternative from the policy logits. This
experiment tests the actual gated Lookahead2 proposal at a single early
decision and measures outcomes with complete simulator continuations.

## Inputs and sampling

- Focal policy is G9q-cd2030, SHA256
  `de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6`.
- Opponent is the frozen continuing G9q checkpoint at 3,935,015,913
  decisions, SHA256
  `ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3`.
- Use the pinned November Gen 9 simulator and engine, 600 originals from
  fresh seed `8264833`, eight paired continuations per changed proposal,
  CPU raw policies at temperature 0.5, batch 32, and A16 leaf scoring.
  Run inside existing allocation `1574525` with a three-hour trial cap.

Originals use the two raw policies. Select the first simultaneous move
request at public turn 5 before either order is committed. The production
Lookahead2 player receives the focal transcript and request and uses eight
worlds, margin 0.0025, two expansion workers, CPU root scoring and a
preassigned seed per original. Map the raw draw and gated choice through
the request's move and switch identities.

Both branches use the original opponent order at the root. They start
with the same simulator seed and the same policy RNG seed for each side.
The same frozen raw policies continue to termination. Keep simulator
corrections for hidden trapping and preserve any accepted opponent order.
A backend search fallback is a recorded raw proposal. Record any root
without the joint request and preserve all original outcomes.

## Verification and decision

The launch requires identical live-parser and replay choices on the pinned
fixture, invariant search input after modifying an unrevealed bench item,
and a complete separate smoke with at least one changed proposal, paired
continuations, and zero fallbacks. Smoke seeds `8264831` and `8264832` and
parity seed `8264830` are outside the primary sample.

The primary estimate is the mean terminal score difference over eligible
originals, with equal weight per original and a zero difference when the
gate and raw draw agree. Ties count 0.5. Report a normal 95% interval over
root means. A lower bound above zero and a point estimate of at least
+1.0 percentage point supports an independent matchup validation. An
upper bound below zero indicates harm. Otherwise report inconclusive.
Report the mean for overriding roots and the trap counts descriptively.
Fail completeness, semantic mapping errors, other forced root rejection,
or a backend fallback rate above 2% of eligible originals. These outcomes
are conditional on the fixed continuation policies. A separate fresh
Foul Play trial is required to estimate transfer.
