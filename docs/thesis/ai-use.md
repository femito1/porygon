# AI assistance record (for the academic-integrity declaration)

Imperial requires students to use generative AI only where their programme allows it and to acknowledge how they used
it. Agree the permitted use with the supervisor before the project period (May 2027) and declare it in the thesis.
This file records the facts needed for that declaration. Refresh the numbers incrementally (old transcripts are deleted after 30 days, so a fresh full scan undercounts):
`python3 scripts/thesis/ai_usage.py --base docs/thesis/data/ai_usage.json > /tmp/u.json && mv /tmp/u.json docs/thesis/data/ai_usage.json`.

## How the work was done
- **Before AI assistance [M, git]:** 4 commits on 2025-03-02/03 (`25462f2` "first version of project" … training-loop
  prototype; +22,514 / −72 lines). No commits between 2025-03-03 and 2026-10-19.
- **With Claude Code (2026-10-19 onward) [M, git, 11-17]:** 385 commits, +88,110 / −26,403 lines; by 11-25, 458 commits, +113,217 / −27,062 lines (`git rev-list --count --since=2026-10-19 HEAD`; `git log --since=2026-10-19 --numstat`). The system as it now
  stands (Porygon: v1/v2 networks, PPO trainer, fastenv, search + fitted evaluation, lookahead2, deepen, human-data
  pipeline, benchmarks, sequential-test tooling) was written in this period by Claude Code agents directed by the
  student.
- **Working pattern (from 2026-11-08):** one *orchestrator* session (Claude) plans experiments, pre-registers decision
  rules, reviews and signs off pre-registrations, fact-checks results and reports to the student; short-lived *stream
  agents* (netv2, fastenv, data, wsp) implement code, write pre-registrations, and arm cluster-side job chains. The
  student set the goals and constraints and made the standing decisions (examples, recorded in `.orchestra/PLAN.md`
  and memory): the target (beat Jaxcalibur, gen9 primary), no distillation of Jaxcalibur, human data rated ≥ 1500 only,
  sequential tests for internal go/no-go only with fixed-n headline numbers, no opponent-specific exploitation of Foul
  Play, monthly-set policy, the delegation of campaign choices to the orchestrator (2026-11-15).
- **Literature work:** the literature review (`docs/paper/lit/`) and the campaign research report
  (`.orchestra/research/REPORT.md`) were compiled by agents with web search; every citation must be re-checked by the
  student before use (agents can misattribute).
- **Research council (from 2026-11-24) [M, `docs/council/sessions/`]:** at the student's request, three models from
  different labs (Claude Opus 5.5, GPT-6.2 Astra, Gemini 4 Carbon) ran read-only and anonymised (A/B/C) through blind
  proposals, cross-critique and rebuttal, on a facts-only brief with cited result ids. The orchestrator then wrote a
  ranked portfolio of pre-registerable kill tests (`PORTFOLIO.md`), and the student signs off before anything runs.
  Session 1 (2026-11-24): 16 proposals → 7 ranked items + follow-ups. Tokens: 14.26M gross / 2.21M fresh (cap 30M gross,
  set by the student; `BUDGET.tsv`). The council's top finding was a documented encoder gap: own Tera types are
  invisible to the net before Terastallizing; the orchestrator re-checked it in the code. Its proposals are
  hypotheses, not results.
- **Commit attribution:** by the student's choice, commits carry only the student's name (no co-author trailers), so
  git history alone does not show AI authorship; this file and the transcripts are the record.

## Usage volume [M, local transcripts, `data/ai_usage.json`; full scan to 2026-11-17 12:33Z + incremental scan to 2026-11-25 12:04Z]
| quantity | value |
|---|---|
| transcript window | 2026-10-19 10:59Z → 2026-11-25 12:04Z |
| main sessions | 13 (10 to 11-17, +3 started after it) |
| subagents (stream / helper agents) | 135 (118 to 11-17, +17) |
| model requests | 18,162 (Claude Opus 5.5 ≈ 99.8%; 14 requests Opus 4.8; 24 `<synthetic>` client-side records) |
| tool calls | 18,111 (Bash 14,993; SendMessage 565; Write 528; Monitor 397; Edit 369; TaskStop 322; Read 309; web fetch 207; …) |
| output tokens | 21.0 M |
| input tokens (uncached) | 1.55 M |
| cache-write input tokens | 307 M |
| cache-read input tokens | 4.79 B |
| by month (requests / output tokens) | 2026-10: 1,864 / 1.36 M; 2026-11 (to the 25th): 16,298 / 19.6 M |
| not included | the research council's members (headless runs in their own worktree; logged in `docs/council/**/BUDGET.tsv`) |

Caveats:
- **Coverage:** Claude Code deletes transcripts older than its `cleanupPeriodDays` setting (30 days by default). On
  11-25 the oldest transcript left on disk was from 10-25, so 10-19 → 10-25 survives only in the 11-17 full scan, which
  the incremental refresh keeps as its base (`increments` in the JSON lists each window). Refresh at least every
  30 days, always with `--base`. A session that spans a snapshot boundary is counted once, in the earlier window.
- Token counts are from the API usage fields, de-duplicated per message id. They exclude other projects, e.g. the
  separate gpu-exploration project that set up cluster access.
- The model id prefix `databricks-` is the serving route, not a different model.

## What the student should be able to show (suggested, for the viva / presentation)
- Every design decision in the thesis explained in their own words (why duplicate pairs, why pre-registration, why
  human-BC init, why the margin gate, why best-first deepening instead of MCTS).
- Re-run one headline result end to end from the repo (e.g. a raw-net vs Foul Play benchmark) and one analysis
  script, on their own.
- Their own writing in the thesis text, with AI use declared as agreed with the supervisor.


## 2026-12-06 assistance update

At the student's explicit request, a Codex orchestrator convened two Codex council members for independent proposals,
cross-examination and revision. They audited previous experiments and produced a research-only Bayesian type-game
solver, an actual-update PPO diagnostic and critical findings about benchmark comparability and information leakage.
The orchestrator independently checked evidence, implemented a fixed-n benchmark audit, integrated the changes, ran
the prescribed repository tests and launched the bounded K7 A16 diagnostic. The council's
[portfolio](../council/sessions/2026-12-06-codex/PORTFOLIO.md) and
[execution record](../council/sessions/2026-12-06-codex/EXECUTION.md) distinguish completed checks from unproven strength claims.
Native Codex council gross token usage was unavailable and is not included in the historical Claude totals above.

The student also requested Antigravity Hydrogen for routine tasks and reaffirmed the intended master's thesis.
Hydrogen was assigned a short read-only cross-reference and thesis-record audit; the orchestrator independently
checked the missing-CSV IDs before documenting the ingestion backlog. Available helper output and usage metadata
are recorded separately after completion, rather than added to unrelated historical usage totals.

Hydrogen Low completed the audit successfully in 72.79 seconds (one turn). It identified the same nine missing CSV IDs
as the orchestrator's independent extraction. Its raw response and tool-reported usage fields are preserved in
[hydrogen-audit-20261206.json](data/hydrogen-audit-20261206.json). Reported input 75,523 / output 4,334 / total 79,857,
with cache-read 123,629 and thinking 2,205 separately reported; these fields are retained without asserting a new gross-token accounting convention.
The historical dated totals remain intact. No scientific result or remote-file existence claim was accepted on the
helper's authority alone.

Overnight, Hydrogen Medium implemented an isolated opt-in dense-Tera auxiliary-target patch and fixtures; Hydrogen Low prepared a primary-verdict bookkeeping draft. The Codex orchestrator reviewed the patch, independently compared200seeded default fixtures, and verified eight source verdicts before CSV ingestion. One extraction field incorrectly named a tolerance as a measured maximum; the reviewed JSON corrects it. Both helpers stopped after bounded tasks. Raw usage metadata: `data/hydrogen-overnight-20261206.json`. No helper changed a live trainer or deployed policy.

A further bounded Hydrogen Medium task prepared dense-target CLI/host transport. The orchestrator reviewed it, preserved existing state-dump support when merging, and ran focused and full integration checks. A strict real-game gate and same-seed diagnostic uncovered71unchanged legacy disagreements with the truth feed; no data-dependent threshold was relaxed and no training was enabled.

Hydrogen Medium then made a bounded target-source correction and fixture update after an independently captured tracker/request/simulator inconsistency. Codex reviewed it, froze a separate preregistration, ran a regression and fresh-seed parity sample, and retained the previous FAILED result. This required no model inputs or new dependencies. Successful target consistency is not reported as battle strength.

Hydrogen Low subsequently inventoried existing evaluation and state-capture tools in a bounded read-only task. Codex reviewed the relevant code, clarified the nominal fixed-iteration schedule and documented why after-game ExIt selection cannot directly support an unbiased early-turn study. Raw response and reported usage are retained in `data/hydrogen-evaluation-inventory-20261206.json`. Codex prepared the engineering smoke runner, focused tests and draft matched-training plan; these are not new scientific strength results.

A second short Hydrogen Low extraction identified the auxiliary-loss reductions and global clipping sites. Codex checked the formulas, added the distinction between clipping gradients and Adam parameter updates, and kept smoke readings descriptive. Metadata/report: `data/hydrogen-aux-gradient-inventory-20261206.json`; reviewed interpretation: council`AUX-GRADIENT-NOTE.md`. No loss coefficient, optimizer or live trainer was changed from this observation.

Hydrogen subsequently drafted the common-pool freezer (84.95seconds) and dense-mode helper
(421.10seconds). Codex reviewed and corrected the freezer, added read-back verification and
regressions, and fixed mode/fixture/process-cleanup issues before integration. The mode task's
tool status was SUCCESS, but its response only said pytest was launched and waiting: it is
not evidence that its tests passed. A resume-helper attempt ended with quota ERROR after
92.01seconds; its partial draft was not integrated or used. The original archive completed
without needing a resume helper. Raw responses and tool-reported usage remain separate from
historical totals: [freezer](data/hydrogen-pool-freezer-20261206.json),
[mode](data/hydrogen-dense-mode-20261206.json), [quota failure](data/hydrogen-resume-pool-20261206.json).
No further Hydrogen requests were made after that quota failure.

Two bounded native Codex reviewers independently checked launch safety and statistical claims,
exchanged objections and identified issues subsequently fixed before the full trial. Codex
implemented the durable mode, process-exit certificates, held evaluation and exact seed audit,
ran397passing repository/trial tests plus existing mock/argument checks, verified a real
CLI/engine preflight, and activated the trial in the existing A40 allocation. Two later
read-only council reviewers challenged the cold-NFS/cache explanation and recommended
measurement before recipe changes. [Launch record](../council/sessions/2026-12-06-codex/TRAINING-LAUNCH.md)
separates measured engineering progress from unproven strength. Native Codex token usage
was unavailable; no invented usage figure has been added.

The two later council members then worked on the independent early-turn diagnostic. One
implemented a163-line research-only simulator clone/parity spike; the other independently
ran and reviewed it, prompting stronger joint-request, live-clone-isolation and full-reseeded-
continuation tests. Codex independently ran the final local gate and the same immutable code
against the cluster's pinned November runtime; both passed. No production collector/actor was
edited, no policy campaign ran and no new strength result was recorded. The remaining
information-boundary/actor/collection work is explicit in the [pilot design](../council/sessions/2026-12-06-codex/EARLY-TURN-PILOT.md).

Codex implemented the frozen-policy bridge, fixed continuation runner and completeness
audit. The two reviewers checked the information boundary, clarified the independent
policy RNGs and challenged the audit's denominator and rejection handling. Codex added
audit regression checks, bound the recorded run to the registered counts, seeds and model
hashes, ran deterministic and mixed-policy engineering checks on the pinned simulator,
and launched the CPU-only registered pilot. The engineering records remain separate from
pilot outcomes. [Execution record](../council/sessions/2026-12-06-codex/EARLY-TURN-PILOT.md).

Codex preserved the failed first pilot, traced its rejected switch to hidden trapping,
and verified the revised handling on the exact battle from the incident before starting
a fresh seed. Codex also recounted archived Lookahead2 search cost by public turn, added
a tested optional cutoff and designed its fixed-budget comparison with Foul Play.
[Cost analysis and proposed comparison](../council/sessions/2026-12-06-codex/FOUL-PLAY-EARLY-SEARCH.md).

## 2026-12-14 experiment assistance

Codex implemented and audited the paired terminal continuation
experiments and the searched PSBot benchmark. Gemini Hydrogen Low
reviewed the tactical-switch comparison and independently identified
PPO metric transfers that could be deferred. Codex incorporated a
switch-frequency control and verified that the GPU metric prototype
preserved CPU update outputs before starting GPU timing. A later
Hydrogen request to locate archived PSBot assets reached a headless
tool-permission limit. Codex recovered the pinned assets and
verified the upstream bridge independently.

[Switch evidence](../council/sessions/2026-12-06-codex/TACTICAL-FREE-ENTRY-20261214.md)
· [PPO benchmark](../council/sessions/2026-12-06-codex/DEFERRED-PPO-METRICS.md)
· [Searched PSBot protocol](../council/sessions/2026-12-09-codex/PSBOT-SEARCH-PREREG.md)

Later on December 14, after Codex reached its usage limit, Claude Code (Opus 5.5)
continued the session. It read the Codex transcript, repaired the G9q checkpoint mirror,
relaunched the failed and pending cluster tests, and wrote up the PSBot app,
checkpoint-screen and knockout-forecast results.

Codex then reviewed Claude's work at the user's request, with the repository mounted
read-only. Claude checked the findings and corrected the queued drivers, two protocols'
decision rules and several overstated sentences.
[Review](../council/sessions/2026-12-06-codex/HANDOVER-REVIEW-CODEX-20261214.md)

## 2026-12-15 to 2026-12-20

Claude Code (Opus 5.5) planned, wrote, ran and analysed the experiments of these days, with the choices delegated to it by the user. Codex reviewed plans, code and
conclusions as an adversary (audits R15 to R79 in `docs/council/sessions/`). Claude checked each finding before adopting it. Two examples where a review changed the record: the statement that the search
"promised +14 and delivered +1" compared unlike quantities and was corrected (R78); a run with reused seeds was stopped and replaced before its results were read (R79).

On 2026-12-20 the user asked for a mathematical argument about looped transformers, built by two AI systems against each other. A Claude subagent built the case and Codex attacked it over three rounds; Claude refereed and recomputed
the main numbers with a separate script. Codex found an error in a table Claude had already given the user, which was corrected. [Verdict and all texts](../duels/2026-12-20-turn-loop/VERDICT.md)

On 2026-12-20 Claude proposed to give the main gen 9 run its own Tera types, after finding in the saved networks that they lack them. Codex confirmed the fault in the code but corrected the argument: the live search already knows the real
types through its simulator, the gen 4 / gen 9 comparison with MissingNo.Zero is not causal, and the planned 4,000 pairs were too few. Claude checked these points, then changed the design before launch: controls that stay blind and train
equally long, and 40,000 pairs a contrast. [Plan with the corrections](../council/sessions/2026-12-20-sight/PLAN.md)
