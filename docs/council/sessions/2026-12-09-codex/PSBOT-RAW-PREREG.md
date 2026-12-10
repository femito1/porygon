# Porygon versus released PSBot raw policy

Measure a reference score against a separate implementation trained with
different data and observations. Porygon uses G9q cooldown 2,035,041,391
and samples at temperature 0.5. PSBot uses the published
`learner_update_024381.pt` with upstream commit
`f55d7a25155dc8c811c46d9cd8345582cd7dab7b`, poke-env 0.15.0, greedy actions,
and both heuristic weight and veto disabled. Play only on a local socket
with duplicate-battle Showdown at revision `7b02eb3` and the repository's
duplicate-battle patch. Pin the compiled server and config archive to SHA256
`1461d2c4acd145a617b96e0a026ee45d9eb9ca9e1d72eefa1f27f4a78444142f`.

Run 128 duplicate team pairs at fixed seed label
`porygon-psbot-primary-8264862` and focal policy RNG seed `8264862`. Play both
games of every pair with teams swapped and a shared simulator seed. Use the
mean of the two scores for each pair and report the mean and ordinary 95%
interval across pairs. Score wins as 1, ties as 0.5 and losses as 0. Report
both clients' counters. Require complete distinct pair/game IDs, exact team
swaps, agreement with each client's results, and at most 1% total invalid
choices and random fallbacks per client. Report unavailable choices
separately. One game runs at a time to keep the focal action RNG order fixed.

The two-pair smoke uses seed `8264861` and is excluded. Use existing Slurm
CPU capacity and a 90-minute cap. Neither policy uses search. The result
calibrates this pair of frozen opponents and simulator rules. Ladder claims
require separate contemporaneous matches.
