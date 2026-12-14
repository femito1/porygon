# Separate immediate defensive Tera from its later value

The previous early rescue intervention prevented direct knockouts
and missed its target for terminal score. Test one explanation
by estimating the value of retaining Tera for later.

Use 768 fresh Gen 9 originals with seed 8264916 on simulator
revision `7b02eb39878f4b486f658a752b38c161379bd352`. The cooled
2.035B G9q network is focal and the frozen 605M G9q network is
opposition, both at raw temperature 0.5. At joint ordinary requests
through turn 15, consider its sampled direct attack and that same
attack with Tera. Select the first request where the
original maximum plausible knockout-before-action probability is
at least 0.75 and own Tera reduces it to at most 0.25, while the
attack meets the previously registered damage floor. The policy
can see the focal side's legal request data and the mechanics
filter can see its own Tera type. Root selection and Tera choice
use the focal view only.

Use eight matched simulator, opponent-order and policy draws for
three arms:

1. Play the sampled ordinary attack, with Tera available later.
2. Play the same attack with Tera now.
3. Play the sampled ordinary attack, with future Tera orders
   masked from the focal policy for the rest of this battle.

Masking a future action leaves all simulator rules intact and
does not change how the opponent observes the battle. Verify
that the third arm never uses Tera and that both arms initially
playing the ordinary attack agree about a direct knockout before
the root move. Continue all branches to terminal outcomes.

The value of the later option is score 1 minus score 3. The value
of spending Tera here, relative to never using it, is score 2
minus score 3. The action's net value is score 2 minus score 1.
Report all three on the same all-originals scale, with zeros
for ineligible originals and ordinary paired 95% intervals.
Also report changes in early losses and root knockouts, Tera use,
and the number of legal Tera requests suppressed. Evidence that
both component gains have positive lower bounds would support
testing a policy that weighs immediate protection against future
use. This three-arm check measures the consequences of use timing
under the frozen policy.

Use the 36 verified engineering games at seed 8264903 and four
draws per root to check that all arms execute. The first 48-game
engineering seed 8264915 contained zero eligible positions under
the narrower same-move menu. Both sets stay out of the primary.

[Early rescue result](../../../../docs/council/sessions/2026-12-06-codex/TEMPO-RESCUE-20261214.md)
