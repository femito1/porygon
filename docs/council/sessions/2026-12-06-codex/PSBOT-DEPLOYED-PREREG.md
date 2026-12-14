# Does our deployed network beat released PSBot with search?

The 64-pair match against PSBot's app with search gave 50.78% (43.38% to
58.18%), which is too wide to answer this. Play a match six times as large
with the network we would deploy.

## Network

Apply the rule in [COOLED-FOUL-PLAY-PREREG.md](COOLED-FOUL-PLAY-PREREG.md)
once that test ends. If no newly cooled network passes it, play cooled G9q
2.035B. The choice is made by the script, before any game here.

## Match

384 mirrored pairs (768 games), raw policy at temperature 0.5, against the
released app with `mix-veto` search at 88,000 iterations per world. App,
checkpoint, engine, sets, simulator and quality limits are those of the
[64-pair protocol](../2026-12-09-codex/PSBOT-SEARCH-PREREG.md).

Three matches of 128 pairs run side by side with team seed labels and
policy seeds 8264940, 8264941 and 8264942, unused in the repository on
2026-12-14. A match is void if its audit fails, if any search has the wrong
budget, or if fewer than 95% of searches finish within PSBot's 15-second
limit. Running side by side could cause timeouts, so this limit also guards
against weakening PSBot. A void match is reported and not replaced. The
pooled result needs all three.

A two-pair smoke with cooled G9q 2.035B at seed 8264939 and 10,000
iterations per world checks the setup first. It is excluded.

## Reading

Pool the 384 pair scores and report the ordinary 95% interval, expected to
be about ±3 points. No early looks.

- **We beat released PSBot** if the lower bound exceeds 50%.
- **PSBot beats us** if the upper bound is below 50%.
- Otherwise the two are level within the interval.

Earlier games are not pooled, because they use other teams and possibly
another network.

## Amendment, 2026-12-14 21:25 UTC, before any qualifying panel

The network comes only from the audited `DECISION.json` of the Foul Play
lane, under that protocol's amended rule. If the lane ends without a decision,
no match is played. A pooled result with a void match is labelled VOID, and a
match needs at least one requested search to be valid.
