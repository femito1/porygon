# Gen 9 lead set prior calibration

The raw PSBot benchmark's 256 original teams showed full coverage for
species, moves, ability, item, Tera type, level, EVs and IVs in the v2
set library. An exploratory analysis of their leads found that conditioning
on the public lead assignment reduced joint log loss by 0.047 nats and
item Brier loss by 0.0195. The latter interval crossed zero.

Check those findings on 4,096 new Gen 9 random teams from the pinned
duplicate-battle simulator build used for the PSBot benchmark. Use
`scripts/fastenv/sets/gen_teams.js` with seed set `8264864`. Use the first
generated Pokémon of each team and only its species as input. The
comparison is between unconditional v2 counts and the existing search
weight rule, lead count plus 0.01 times total count. Read the true set
only to score the predictions.

Report coverage and reductions in joint move, ability, item and Tera
log loss and multiclass item Brier loss. Use an ordinary 95% interval
over teams. Advance to testing action effects if every lead has library
support, the joint reduction's lower bound exceeds zero, and the item Brier
reduction is at least 0.01 with a lower bound above zero. This is a calibration test at the lead
reveal under one simulator build. Later observations, tactics and win rate
require separate tests.
