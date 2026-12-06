# Early-turn continuation pilot: engineering design, not a registered result

The short/long-game split is outcome-conditioned. It cannot tell us whether early decisions
caused losses. Select roots using public turn numbers before knowing winners, then compare
preselected legal actions using full continuations independently of the value head.

## Smallest useful experiment

Start with100original battles using frozen raw policies, with focal policy/checkpoints,
opponent panel, game/actor/continuation seeds, code/build hashes and budgets registered before
collection. A first within-network panel is easier to validate than a Foul Play bridge;
its findings must not be described as explaining the Foul Play-specific gap.

Select the first joint normal-move request at each public turn5/10/15, before either player
submits a choice. Record early endings, missing eligible roots, one-action states and all
failures in the original100-battle denominator. Never replace them with later games based
on outcome or availability. Keep the root's two private client prefixes and complete simulator
serialization; existing FastEnv conversion dumps alone lack full queue/PRNG state.

At an eligible root compare two actions selected before rollouts: the frozen policy's sampled
baseline and its highest-probability different legal action. If only one is legal, report it
as ineligible. Do not select the winner of several noisy rollout estimates and then report
that selected estimate as unbiased tactical regret. A later action-generation method needs
its own held-out assessment.

For each action use a fixed small number of independent future seeds (proposed8), with
paired simulator seeds across candidates and separate per-trajectory actor RNGs. Hold the
opponent's root action fixed from its own legal observation, without exposing the focal
candidate. Continue both frozen policies to a terminal outcome; a one-ply critic score is
not the outcome. Choose the safety cap before collection; preserve and report every
administrative truncation/rejection/crash. An incomplete pilot fails its engineering gate
rather than silently dropping inconvenient trajectories.

Report preselected action contrasts, ties0.5, by turn. Cluster every side/turn/action/seed
from one original battle together:800continuations do not create800independent root games.
The full hidden world is used by the simulator, so these counterfactual comparisons are
diagnostic information. They do not produce a deployable hidden-state oracle or establish
a stronger legal-information search policy.

## Required engineering gates before collection

Showdown supplies `Battle.toJSON/fromJSON`, `restart(send)` and `resetRNG`; our `SimBattle`
wrapper does not yet expose a reviewed production restore interface. A research-only spike
can bind callbacks without changing training or serving code. It must demonstrate:

- Original and restored full continuation agree before reseeding, including outcome,
  both players' delivered streams, requests, observations, masks and accepted choices.
- Two clones do not mutate each other or the saved root; repeated restores/reseeds reproduce
  the same continuation; a forced legal root action is actually accepted.
- Each tracker is rebuilt only from its own client's prefix. The actor receives legal
  observations/masks, with no opponent request, auxiliary truth labels or private JSON.
- A joint normal-move boundary has no already submitted hidden choice. Turn number alone
  is insufficient: forced-switch/wait requests need explicit handling.

Passing a simulator clone spike clears only its tested transport/parity cases. It does not
validate trained-policy capture, actor RNG isolation, the complete information boundary or
the100-battle statistical protocol. Freeze and test those pieces before running the pilot.

## Mechanics progress — 2026-12-06 18:18UTC

The isolated [clone spike](../../../../scripts/netv2_early_turn/README.md) passed locally and
against the cluster's pinned November runtime after adversarial review. In its one scripted
fixture, original/restored continuations matched every delivered stream, request, observation,
mask and legal choice through turn46; two reseeded clones matched through turn47. All26legal
root choices were accepted, and advancing one clone left another unchanged. This is unit/
engineering verification, not a new battle-strength result or a completed pilot.

## Frozen-policy run — 2026-12-06 19:48 UTC

The runner and audit now implement the design. Each simulation actor receives its own
tracker's observation fields and mask. Each action pair shares the future simulator seed.
The two branches use independent policy RNGs and share the fixed opponent root choice.
The audited score difference compares those two chosen actions in the sampled worlds.

Real pinned-runtime verification produced byte-identical records for two repeats of one
original battle and 12 continuations. A second check against the cooled incumbent used
10 originals and completed all 120 planned continuations in 43.63 seconds, with zero choice
rejections. The audit rejected missing, duplicated, errored and truncated trajectories and
incorrect missing-turn lists. [Engineering evidence](evidence/early-turn-actor-gates.json).

The CPU-only pilot is running on two cores in existing data host job1566900. It uses
100 original games, up to 4,800 continuations, and a three-hour wall cap. Source85d28ee and
the exact checkpoint/build hashes, registered counts and seed were checked before collection.
The experiment lives at `/vol/bitbucket/fr1226/porygon-ws-netv2/council/early-turn-pilot-20261206`.
`STATUS`, `pilot.jsonl`, `FAILED`, `AUDIT.json` and `VERDICT.txt` capture execution and the
terminal audit. At 19:49 UTC, all 100 originals had finished, with 294 root records and 93
continuation records in the live log. Those counts are progress only.
The fixed experiment covers one within-family matchup. Results for the
Foul Play matchup require a separate evaluation. [Launch evidence](evidence/early-turn-pilot-launch.json) ·
[Binding protocol](../../../../scripts/netv2_early_turn/PILOT-PREREG.md).

## Hidden trapping and fresh pilot, 2026-12-06 20:14 UTC

The first run finished 100 originals and attempted all 4,704 continuations. Showdown
rejected the alternate switch at game 68, turn 10, in all eight alternate branches. Its
strict audit therefore failed and produced no score estimate. The original records and
protocol remain available. [Failure and recovery evidence](evidence/early-turn-trap-incident.json).

The revised protocol estimates the outcome of proposing an action in the actual client
protocol. When a root switch triggers a confirmed hidden trap, the frozen policy receives
the corrected request and plays from it. An accepted opposing action stays committed. An
unrelated forced rejection still fails the run. A first preflight exposed that the tracker
can clear its notification flag despite a live corrected request. The final gate verified
the actual pending choice, corrected mask and terminal continuation for the original
failure case against the pinned November simulator.

Fresh seed 8264704 started after that gate on the existing CPU data host. It has the same
100 originals, eight replicates per action, models, caps and fixed completeness audit.
Canonical run directory is `/vol/bitbucket/fr1226/porygon-ws-netv2/council/early-turn-pilot-v2-recovery-20261206`.
[Revised protocol](../../../../scripts/netv2_early_turn/PILOT-V2-PREREG.md).

## Audited result, 2026-12-06 21:34 UTC

The registered fresh seed completed all 100 originals and 4,704 continuations in
1,138.1 seconds [M]. The independent audit of the raw records matched the cluster
audit exactly. There were 191 ordinary simulator choice rejections and zero
confirmed root-trap branches in this seed. The original incident remains in its
separate regression record.

| Public turn | Eligible originals of 100 | Alternate minus baseline [D] | Exploratory 95% interval |
|---|---:|---:|---:|
| 5 | 99 | +3.16 pp | −1.62 to +7.93 pp |
| 10 | 99 | −0.25 pp | −5.67 to +5.16 pp |
| 15 | 96 | −2.08 pp | −5.95 to +1.78 pp |

One state at each of turns 5 and 10 had a single legal action. Four games ended
before turn 15. Intervals cluster by original battle and all include zero.
The strongest estimate is at turn 5, with substantial uncertainty. This test
compares specific proposals in one matchup against our cooled incumbent.
[Audited result and raw-log checksum](evidence/early-turn-pilot-v2-result.json).
