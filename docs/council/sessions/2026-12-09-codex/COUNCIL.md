# Adversarial council and experiment result

Date: 2026-12-09 to 2026-12-10  
Scope: improve early-game strength, sample efficiency, and the quality of claims
about world-best performance.  
Council: Codex Scientist (proposal and evidence audit) and Codex Red Team
(counterproposal, attack on assumptions, and resource audit).

## Decision

The best supported next direction is to improve first-person early-action
ranking. A preregistered diagnostic has now found useful signal beyond the
current action: on 192 fresh turn-five roots, a held-out selector over up to
four legal action families improved terminal score by 2.47 percentage points
on average over the sampled policy action (ordinary 95% interval 0.28 to 4.67
points). This is a search headroom result, not a deployable policy gain. The
selector gets eight continuation outcomes per root to pick an action; a live
bot cannot see those outcomes. The run compares one frozen opponent checkpoint,
and the result needs replication on untouched roots and a second opponent.

Next, train a small legal-action ranker from the public, first-person turn-five
observation and mask. Keep the current policy as the behavior baseline. Train
on independent continuation targets, with opponent orders and simulator seeds
shared across action candidates. Evaluate a frozen ranker on new roots and a
second opponent before trying PPO, changing the optimizer, or shipping any
policy change. Use the same-turn and same-team paired full-game score as the
decision metric. Do not filter or balance on final game length.

## What happened and how it was checked

The trial was registered before launch at seed 8264841. It reused the existing
Slurm allocation, four CPU cores, pinned simulator and policy checksums, and a
three-hour cap; it requested no GPU allocation. It finished with 192/192
original games and 11,936/11,936 terminal continuations, with no failed runs.
The audit independently reproduced the cluster result from the archived raw
JSONL. One root's switch candidate was rejected as trapped in all 16 paired
continuations and corrected by the simulator. The preregistered analysis keeps
it. A post-hoc sensitivity check excluding that root gives +2.39 points
(95% interval +0.19 to +4.59), so it does not explain the direction. This
sensitivity is descriptive and does not replace the registered primary.

The primary candidate set was the policy's sampled move, plus the highest
logit alternative in each available normal-move, switch, and Tera family.
Replicates 0-7 selected and 8-15 evaluated; then the panels were swapped. This
cross-fitting limits same-seed selection optimism. The root mean is +2.47
points. The two one-way held-out estimates are +2.21 points (95% interval
-0.28 to +4.71) and +2.73 points (+0.11 to +5.36). The preregistered gate says
PROMISING because the averaged estimate is at least +2 points and its interval
excludes zero. The split estimates expose uncertainty hidden by that single
gate. No inference is made about general play or the fraction of this headroom
a learned ranker can recover.

The full compressed trajectories, preregistration, source hashes, and
independently reproduced audit are in `evidence/`. The original run remains on
the cluster under
`/vol/bitbucket/fr1226/porygon-ws-netv2/council/turn5-headroom-20261209/`.
The experiment code was pinned to commit
`6215bff13af76a26f4dcad1f59ec454c620e0ecc`.

## Adversarial exchange

**Scientist's case:** the old LA2 result was near zero, but it only tested two
actions on roots where the current gate had already overridden the policy. It
also reused a fixed opponent order. The existing logged alternatives show
possible early-action headroom. Test multiple legal action families with
freshly sampled opponent orders and independent continuation seeds. If this
shows gains, learn a first-person scorer rather than adding a larger search
tree that calls the same critic.

**Red Team's objection:** a good action on an oracle's hidden state is not a
good action available from the public observation. A selector scored with the
same critic that proposes its moves can merely amplify critic error. Even
cross-fitted outcomes may not transfer to other teams, policies, or opponents.
The set of four candidates is narrow, and a shared opponent order estimates a
paired intervention against that order, not robust play.

**Revision after challenge:** the initial proposal's fixed opponent order was
removed. The measured contrast samples the opposing initial order per
replicate and pairs it across all focal candidates; selection and evaluation
use disjoint replicate panels. The red-team critique still stands for live
deployment, so the result authorizes only a first-person ranker prototype and
a fresh external-opponent test. A privileged hidden-state oracle, critic-only
rollouts, or final-duration strata do not qualify as validation.

The council also considered a mixed strategy gate. A toy matrix with two
opposing pure equilibria and one dominated compromise action shows that
choosing the highest-supported pure action can expose a strategy that a
distribution over the equilibrium actions protects. The current gate's
threshold can concentrate mass on one action. An archive audit found this
mechanism affects a minority of decisions, and a mixed strategy is not
automatically superior when the payoff matrix comes from the same imperfect
critic. It remains a cheaper secondary test: preserve the trigger, randomize
only among already supported legal candidates, and compare on independent
continuations. Do not prioritize it ahead of converting the stronger measured
action-ranking signal into a public-observation predictor.

## What the council challenged and settled

### Does 75% against Foul Play mean we beat Jaxcalibur?

No. The historical estimate compares reported peak Elo values of different
agents and eras. A single transitive Elo model turns the old 216-point gap
into 77.6%, but that calculation does not identify a matchup rate. Jaxcalibur
author reporting and newer MissingNo.Zero results also make the old comparison
stale; budgets, opponents, versions, and metagames differ. A 75% Foul Play
milestone remains useful for local progress but is neither necessary nor
sufficient to beat the best adaptive bot. Report contemporaneous direct
matches when authorized, plus the fixed Foul Play budget, stronger-budget
sensitivity, and a multi-opponent matrix. Never label an Elo conversion as a
measured head-to-head result.

### Why do we lose more often in short games?

The existing table shows 53.4% in games shorter than 25 final turns versus
64.6% in longer games. Final length is determined by choices, teams, and
outcomes, so those groups do not identify a causal short-game weakness.
The old descriptive gap is large enough to motivate diagnosis, not a claim
that we should prolong games. Select roots by fixed pre-action turns and
public threat features; report early losses and the full population. Measure
action effects with paired continuations and then fresh full games.

### Should we immediately change the optimizer or run longer?

No. A training run is expensive and the existing evidence does not isolate
optimizer choice as the limiting factor. The latest measured 20-update sample
spends about 41% of wall time in PPO update work. First profile synchronization
and batching, then require an end-to-end throughput improvement with identical
policy and data. Keep AdamW as the control. Any later optimizer comparison
must match training decisions and wall time and restore optimizer state
correctly. The measured Dense Tera run consumed 59.91 A40 GPU-hours for 210M
decisions; this is a local budget fact, not an estimate of hours to expertise.
No reliable GPU-hour forecast to world-best is available.

## Ranked research plan

1. **First-person ranker for early actions.** Learn action advantage from
   independent, paired terminal continuations. Inputs must be legal public
   observations and masks only. Start with turn five, then add turn and
   threat categories. Freeze policy and checkpoint while collecting labels.
   Fresh roots and an independent opponent are the acceptance test.
2. **Opponent belief and damage/order features.** Estimate a distribution over
   plausible active sets and correlated item, ability, and type hypotheses.
   Use public battle evidence and legal mechanics. Test held-out Brier score,
   coverage, and threshold-sensitive action flips before an RL finetune.
   Keep hidden team information out of policy inputs.
3. **Mixed strategy gate.** Test equilibrium-supported randomization on
   independent continuations while preserving the current override trigger.
   Treat it as a separate intervention from the ranker.
4. **Throughput.** Trace one representative update first. Remove host/device
   synchronization or improve batching only if paired profiling shows a
   material end-to-end gain without changing the learner's update semantics.
5. **Optimizer, representation, and algorithm.** Compare a supervised
   advantage readout before larger PPO/ExIt changes. For any training fork,
   match decisions, environment mix, evaluation seeds, and elapsed compute;
   save intermediate checkpoints and report learning curves, not only the
   best checkpoint.

Papers and implementations worth using as design references include ReBeL
(belief-state search), Student of Games (imperfect-information planning),
Phasic Policy Gradient (separating policy and auxiliary representation
updates), and PSBot's public training notes (throughput profiling). These
motivate experiments; they do not transfer results or guarantee gains in this
simultaneous Pokémon setting. PSBot's released raw checkpoint is a promising
independent offline opponent for the next benchmark. Its author's peak ladder
rating is not a calibrated strength comparison to our local test.

Sources: [Jaxcalibur project](https://jaxcalibur.github.io/),
[MissingNo.Zero](https://github.com/nickgreenquist/missingno-zero),
[PSBot code and release](https://github.com/GuraseesWasNotAvailable/pokemon-showdown-rl),
[PSBot technical notes](https://github.com/GuraseesWasNotAvailable/pokemon-showdown-rl/blob/main/docs/DETAILS.md),
[ReBeL](https://proceedings.neurips.cc/paper/2020/hash/c61f571dbd2fb949d3fe5ae1608dd48b-Abstract.html),
[Student of Games](https://doi.org/10.1126/sciadv.adg3256), and
[Phasic Policy Gradient](https://proceedings.mlr.press/v139/cobbe21a.html).

## Resources checked

- Repository evidence: preregistrations, fixed-budget Foul Play runs,
  continuation audit code, archived game-length analysis, training timing,
  and existing simulator/policy infrastructure.
- Slurm: an existing allocation on `parrot` provided the test's four CPU
  cores. The experiment finished; no additional GPU, VM, or allocation was
  needed.
- External research and bot sources: Jaxcalibur's project page, the
  MissingNo.Zero README, the MIT-licensed PSBot repository and release, ReBeL,
  Student of Games, Phasic Policy Gradient, and the PSBot technical notes.
  Web research used the configured websearch service. External performance
  figures are treated as author reports.
- Antigravity Hydrogen: the noninteractive plan request returned a provider
  `429 RESOURCE_EXHAUSTED` with quota reset roughly 78 hours later. No useful
  council output was available from that provider; the two Codex reviewers
  performed the debate directly.

## Limits and next acceptance gate

No live policy change has been made. The ranker has not yet been trained.
PSBot has passed only an offline legality smoke on its own recorded streams:
all 359 decisions in nine first-person games mapped to a legal action with no
random fallbacks. This checks inference loading and action mapping, not game
strength or tournament integration. The raw checkpoint, upstream source,
fixture, and receipt are pinned in `evidence/PSBOT-LEGAL-REPLAY.json`. No direct
Jaxcalibur match was run. The immediate next study
must preserve first-person information, pair candidate continuations, include
an unseen-root holdout, and evaluate against a second frozen opponent. If that
works, train the smallest useful ranker and run a preregistered full-game
comparison against the unchanged policy. Track wins, ties, losses, game
length, early-turn results, and decision budget together.
