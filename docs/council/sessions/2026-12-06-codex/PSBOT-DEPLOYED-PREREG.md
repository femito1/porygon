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

## Amendment, 2026-12-15 evening, before any registered game

The lane ended on 2026-12-15 10:38 UTC without playing. After the two-pair
smoke it failed to copy the chosen network over a read-only file, so seeds
8264940 to 8264942 are unused. The decision it had read, "reference", came from a
Foul Play lane whose reference arm was void. That question is now answered by
[FPDEPLOY](../../../../scripts/netv2_ledger/FPDEPLOY-PREREG.md). Changes, with
everything else as above:

1. **Network.** The final FPDEPLOY decision chooses it: cooled 4.960B on PROMOTE,
   cooled 2.035B on KEEP. Without a final decision nothing is played.
2. **Setup check.** Three excluded two-pair matches (seed 8264939) run side by
   side at the full 88,000 iterations. If a budget is wrong or under 95% of
   PSBot's searches finish in time, the lane stops before a registered game. The
   10,000-iteration smoke could not show this.
3. **In time** means PSBot had the result within 15 seconds by its own log. Until
   now any returned result counted, however late.
4. **Broken match.** A match that crashes or runs longer than 8 hours is void,
   with its reason in `VERDICT.json`, and makes the pooled result VOID.
5. Driver and scorer: `run-after-fpdeploy.sh` and `pool.py` in
   `scripts/netv2_resume_20261214/psbot/`.
