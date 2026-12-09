# Testing early-only search against fixed-budget Foul Play

The archived all-turn LA2-2030 benchmark logged 35,076 searches against Foul Play.
Through public turn 15 it logged 17,197 searches and 3,761 of the 7,470 overrides.
That window accounts for 65.6% of recorded engine expansion CPU time and 54.4% of
the sum of logged search elapsed times. The elapsed sum can overlap across battles.
These measurements describe the original games and give a rough cost profile.
A policy change can alter both the positions it visits and total wall time.
[Source logs and sums](evidence/foul-play-early-search-cost.json).

The existing Lookahead2 player now accepts `through_turn=15`. It uses the usual
policy sample and margin rule through turn 15, inclusive, then plays the raw policy.
The incumbent settings and checkpoint give a clean first test because their
search configuration is known. The normal benchmark loader resolved the frozen
checkpoint and reported the requested cutoff, eight worlds and 11 workers in a
cluster CPU smoke. Use the same checkpoint, temperature 0.5, margin
0.0025, eight worlds and 11 workers in the early arm. Use `margin=inf` on the same
player as the raw arm. Keep the current Foul Play iteration wrapper at 200,000
iterations per nominal second and verify each block's iteration log.

Proposed first comparison is 1,000 fresh duplicate pairs per arm, ten 100-pair
blocks, rotating arms as the slot runner does. Freeze a fresh team seed, server
build, code, checkpoint and engine before collection. The primary contrast is
early-only minus raw terminal score across all games. Require both complete
denominators, verified swapped teams within each pair and matching ordered full
team sets across arms. The existing slot report's common-ID intersection alone
does not verify that. Preserve deviations and treat a wide paired interval as
inconclusive. Report actual wall time, engine CPU time and per-turn search counts
alongside the score. Final-length groups can be shown as descriptive diagnostics.

A follow-up with full search on matched teams would estimate how much strength the
cutoff gives up and how much compute it saves. The historical all-turn score on a
different team draw cannot supply that paired contrast. At the prior all-turn
benchmark's 3.01 hours per 500 pairs, 1,000 pairs cost about six slot hours per arm
as a rough planning reference. The early and raw arms could be faster. This is
prepared for the fixed-budget harness, pending a full integration smoke and a free
benchmark slot. The held Tera evaluation already has a slot claim.

## Cluster execution, 2026-12-07

The two-pair-per-arm fixed-budget smoke is running on four CPU cores in data
host job1566900.26. It uses two instances of the actual Foul Play opponent
and the real incumbent checkpoint. Smoke paths and the 30-minute cap are in
the launch evidence. The manifest confirms the intended builds and checkpoint. Both player
loader checks passed. Server gameplay and completeness are still pending at
this observation.

A second cluster step waits for the smoke, independently audits its games,
hashes the inputs and submits the full 1,000-pair-per-arm run if those checks
pass. Submission uses `afterany:1575733`, so the full benchmark runs after
the held Tera evaluation reaches a terminal state. A failed smoke writes
`FAILED` and blocks submission. Neither step needs a laptop process.

The official plan is frozen under
`/vol/bitbucket/fr1226/porygon-ws-fastenv/council/early-search-fp-primary-20261207`.
Check `STATUS`, `FAILED`, `JOB_ID`, and eventually `AUDIT.json` and
`VERDICT.txt`. Smoke results are operational verification. Five audit tests
and nine Lookahead2 tests passed locally.
[Registered protocol](FOUL-PLAY-EARLY-SEARCH-PREREG.md) ·
[Launch evidence](evidence/early-fp-launch.json).

## Smoke timeout and GPU retry, 14:33 UTC

The first smoke completed four raw games and two early-search games. The
early arm was still playing when its 12-minute block limit expired. The
completed Foul Play iteration logs passed. All 47 logged search calls were
at or before turn 15. The gate rejected the incomplete result and the
primary job was never submitted. The score from this partial smoke is
excluded from strength inference.

The retry uses the data host's idle A16 for leaves, four CPU cores, 25 minutes
per block and a 60-minute total runner cap. It runs with fresh smoke tag
8264813. The official plan, checkpoint, statistical rule, cutoff and Foul
Play budget are the same as before. Slurm steps1566900.32 and1566900.33 are
running the smoke and submission gate. The separate retry directories retain
the first failure intact. If the new gate succeeds, the primary job will
still use the dependency on Tera evaluation job1575733.
[Failure and retry evidence](evidence/early-fp-gpu-retry.json).

## GPU smoke passed and primary queued

The A16 retry completed at 14:38:52 UTC. All four games in each arm finished
with no pregame refusals. The independent audit verified complete client/server
records, the exact swapped and cross-arm teams, and iteration checks. All 72
logged early searches respected the cutoff and 12 overrode the sampled policy.
These games are excluded from the primary estimate.

Primary job1576614 was submitted at 14:39:04. Slurm confirms it depends on
the held Tera evaluation1575733. The immutable input manifest SHA256 is
`0af8e362b269706cec5d78e7cdea47019427c5e4349c88123ca99e5a3f20dd05`.
As of 16:17 UTC the Tera treatment had added 73.32 million decisions without
a guard marker. [Audited smoke and scheduler evidence](evidence/early-fp-smoke-pass.json).

## Primary result, 2026-12-09

Job `1576614` ran from 06:37 to 15:24 UTC. All 1,000 matched team pairs per
arm completed, for 4,000 games in total and zero pregame refusals. Against
fixed-budget Foul Play at 200k, the raw policy scored **58.85%** and search
through turn 15 scored **59.55%**. The paired difference was **+0.70 percentage
points**, with a **95% interval of −2.20 to +3.60 points**. The registered
decision was **INCONCLUSIVE**. The interval leaves room for a small gain or harm.

The audit verified 34,412 search decisions within the turn cutoff, including
7,361 overrides, along with matching teams and Foul Play iteration checks.
Running the frozen auditor again reproduced the original output byte for byte.
[Audit and raw record hashes](evidence/early-fp-primary-20261209.json)

## Override timing and the turn-5 diagnostic

A room-by-room recount found at least one override in **1,934 of 2,000**
treatment games. **1,381 games** had an override by turn 5. Among games
with an override, the median first override was on turn 3.

| Public turns | Searches | Overrides | Median gap on the search value scale |
|---|---:|---:|---:|
| 1–5 | 11,384 | 2,328 | 1.70 points |
| 6–10 | 11,638 | 2,522 | 1.74 points |
| 11–15 | 11,390 | 2,511 | 1.84 points |

The gate regularly intervened early. These counts describe decisions under
the treatment policy. The reported gaps are search estimates. The paired
full-game experiment estimates the effect of the complete gate.
[Timing recount and code](evidence/early-fp-override-timing-20261209.json)

The next diagnostic should compare the **actual Lookahead2 proposal and
its sampled raw action at the same turn-5 root**, using the validated
clone-and-continue harness. The prior turn-5 replication compared the
highest-logit alternative with the sampled action. Use fresh original
battles, freeze the action sampler and both continuation policies, and
pair simulator and actor randomness by root. Report terminal score
differences over all eligible originals, with a zero difference when both
policies propose the same action. Report the override subset as a secondary
estimate. Preserve the corrected-request behavior for hidden trapping.
[Existing turn-5 protocol](../../../../scripts/netv2_early_turn/TURN5-REPLICATION.md)

The engineering check is to replay each player's public transcript and
own request into the production search input. The replay must preserve the
raw draw, semantic action identities and search choice for a fixed seed.
Changing an unrevealed opposing Pokémon in the simulator must leave the
root input and proposal identical for the same visible transcript and own
request. The full simulator clone supplies outcome labels. Register the
screening threshold, root count and time budget after this check and before
collecting strength outcomes.

### Completed turn-5 diagnostic, 2026-12-09

The actual Lookahead2 proposal gained **+0.19 percentage points** over
the sampled raw action at the same turn-5 positions. The 95% interval was
**−0.92 to +1.29 points**, giving the registered decision **INCONCLUSIVE**.
All 600 originals yielded eligible roots. The gate and raw draw agreed
on 472 roots, each contributing zero to the estimate. The 128 overrides
produced 2,048 continuation games. Their descriptive mean was +0.88 points.
There were zero search fallbacks and zero root trapping rejections.
These results concern the frozen G9q continuation matchup.
[Registered protocol](../../../../scripts/netv2_early_turn/TURN5-LOOKAHEAD-PREREG.md)

The live message handler and replay produced the same raw and gated
action on the pinned fixture. A change to the unrevealed bench item
preserved the search input. The primary ran for 29 minutes on the
existing A16 allocation. The standard audit reproduced byte for byte.
A separate recount matched the interval and verified all 600 root seeds.
[Audit and provenance](evidence/turn5-la2-20261209.json) · [Raw records](evidence/turn5-la2-primary.jsonl.gz)
