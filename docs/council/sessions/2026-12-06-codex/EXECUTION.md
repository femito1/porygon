# Execution record — 2026-12-06

## Completed

- Two independent Codex council members exchanged explicit objections and revised their proposals. Their reports retain disagreements and distinguish mechanics, proxy results and demonstrated strength.
- Research-only joint-type Bayesian solver implemented; toy games, correlated priors, legal masks and exact saddle-gap checks tested. No battle adapter or production integration is claimed.
- Strict fixed-n benchmark audit implemented and run directly against F3915's remote logs: 494 complete pairs out of 500 planned, 989 completed games out of 1,000. Result and final-length recount saved under `evidence/`.
- R3915, F3915 and the independent audit/recount appended to the thesis result tables. Historical readings preserved.
- Native council source changes were isolated in existing worktrees. Pre-existing root changes and the unrelated fastenv script edit were preserved.

## PPO mechanics diagnostic K7

Launch is bounded to an existing A16 data-host allocation, with frozen code, source, checkpoint, Showdown pack and preregistration. Maximum total execution budget is two hours. Smoke and official data are separate. Both failures and successful completion must write durable status files. No main trainer or deployed player is changed.

The adversarial review blocked the first draft because the runner did not enforce all registered recipe and restored Adam-group settings. Those checks must pass before launch. Actual launch state, manifest and result are appended below after verification.

K7 compares actual Adam updates; it cannot establish stronger battle play. The subsequent 100M-arm experiment is a reviewable design requiring an implemented independent-block collector and its own immutable preregistration. It is not automatically launched by a K7 mechanics pass.

## Validation

Before K7 integration: 33 focused tests passed (21 Bayesian-game tests, 8 existing lookahead2 tests, 4 benchmark-completeness tests). K7 adds its own production-update/optimizer validation tests. Final integrated validation is recorded below.

## Continuing work

Highest-value next question after K7 is an actual outer-rollout comparison with preserved inner optimization and equal-compute validation. The independent early-turn continuation harness and legal search observation adapter are designed but unimplemented. There is no claim of a new stronger policy, a completed long training fork or a world-best result.
