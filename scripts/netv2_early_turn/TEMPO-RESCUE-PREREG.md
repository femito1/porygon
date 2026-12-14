# Rescue an early move threatened by a faster knockout

Play 1,024 fresh Gen 9 originals at seed 8264904 using the local
simulator at commit `7b02eb39878f4b486f658a752b38c161379bd352`.
Use cooled G9q at 2.035B against cooled G9q at 605M, both raw
temperature 0.5. Screen ordinary joint requests on turns 1 through 15,
using the focal player's view and its sampled non-Tera move. The
mechanics layer can see the focal player's own private Tera type from
its request. Each raw network still receives its checkpoint's
observation specification.

A maximum forecast of at least 0.75 for being knocked out before
acting triggers a search over the other legal direct attacks. A
candidate must reduce this forecast to at most 0.25 while dealing at
least the greater of 18% of opposing maximum HP or the raw move's
forecast damage less 10 percentage points. Consider Tera only when
no ordinary move qualifies. Use the candidate with lowest forecast
knockout risk, highest forecast damage, then lowest action index.
For Tera, simulate the known own Tera type in the mechanics layer.
Use the first qualifying request per original.

For the primary, intervene at that request only if the focal net's
opponent-action head puts enough probability on a knockout before
acting. This expectation uses the same mechanics risk for each
opposing attack, with ordinary and Tera attack mass combined because
the opposing Tera type is unknown. Require at least 0.20 to change
an ordinary move and 0.45 to spend Tera. Report the rule with only
the maximum-threat screen as a secondary comparison at the same
roots. Score both counterfactual actions through the end of the
game. For every root draw eight opponent actions from the frozen
opponent. Match the simulator and continuation policy random seeds
within each raw/rescue pair. Both branches continue under the
ordinary frozen policies.

The primary endpoint is the rescue-minus-raw terminal score in
percentage points across all originals. Unchanged originals contribute
zero. Also report the reduction in direct knockouts before attempting
the move at the root and the reduction in game losses before turn 25.
Use ordinary 95% intervals over original-level averages. Advance if
the terminal score gain is at least +0.50 points and both it and the
root knockout reduction have positive lower bounds. Stop if the
terminal score's upper bound is below +0.50 points. Otherwise report
the run as unresolved. This tests a single correction against a
frozen in-family opponent before considering an end-to-end policy.

On the archived 48-game Foul Play development corpus, the
maximum-threat candidate appeared in four games. The reply weights
help distinguish a plausible knockout from one the opponent is
unlikely to attempt. The 36-game engineering smoke, seed 8264903,
uses four draws. Both development sources are excluded from the
primary. The analysis will report all originals, selected roots and
branches, including how often the candidate requires Tera.
