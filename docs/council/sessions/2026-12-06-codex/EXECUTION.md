# Execution record — 2026-12-06

Latest status18:05UTC: the full matched treatment arm is running in existing A40 job1567793;
the fixed8000-pair evaluation is held as1575733. [TRAINING-LAUNCH.md](TRAINING-LAUNCH.md)
records the immutable artifacts, launch checks and cold-NFS performance issue. Earlier statements
below that no full trial has started are historical. No new playing-strength result is available.

Productive follow-up while training runs: the two council members implemented and challenged
an isolated full-battle clone/parity spike. The final gate passed locally and on the actual
November cluster build at18:18UTC. [Early-turn pilot design](EARLY-TURN-PILOT.md) records the
next actor/selection/analysis pieces; no tactical improvement or completed pilot is claimed.

## Completed

- Two independent Codex council members exchanged explicit objections and revised their proposals. Their reports retain disagreements and distinguish mechanics, proxy results and demonstrated strength.
- Research-only joint-type Bayesian solver implemented; toy games, correlated priors, legal masks and exact saddle-gap checks tested. No battle adapter or production integration is claimed.
- Strict fixed-n benchmark audit implemented and run directly against F3915's remote logs: 494 complete pairs out of 500 planned, 989 completed games out of 1,000. Result and final-length recount saved under `evidence/`.
- R3915, F3915 and the independent audit/recount appended to the thesis result tables. Historical readings preserved.
- Native council source changes were isolated in existing worktrees. Pre-existing root changes and the unrelated fastenv script edit were preserved.

## PPO mechanics diagnostic K7

Launch is bounded to an existing A16 data-host allocation, with frozen code, source, checkpoint, Showdown pack and preregistration. Maximum total execution budget is two hours. Smoke and official data are separate. Both failures and successful completion must write durable status files. No main trainer or deployed player is changed.

The adversarial review blocked the first draft because the runner did not enforce all registered recipe and restored Adam-group settings. Those checks were added and six focused K7 tests passed before launch. Actual launch state, manifest and result are appended below.

K7 compares actual Adam updates; it cannot establish stronger battle play. The subsequent 100M-arm experiment is a reviewable design requiring an implemented independent-block collector and its own immutable preregistration. It is not automatically launched by a K7 mechanics pass.

## Validation

Before K7 integration: 33 focused tests passed (21 Bayesian-game tests, 8 existing lookahead2 tests, 4 benchmark-completeness tests). K7 adds its own production-update/optimizer validation tests. Final integrated validation is recorded below.

## Continuing work

Highest-value next question after K7 is an actual outer-rollout comparison with preserved inner optimization and equal-compute validation. The independent early-turn continuation harness and legal search observation adapter are designed but unimplemented. There is no claim of a new stronger policy, a completed long training fork or a world-best result.

## Verified launch

- Submitted and observed running on existing data-host job **1566900**, node **parrot**, step **1566900.3 / nv2-k7s0**; launcher PID1008209. At01:10UTC, **smoke passed and STATUS=OFFICIAL**. No new allocation was requested.
- Remote run: `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/k7-actual-updates-20261206`. Launcher log: `/vol/bitbucket/fr1226/porygon-ws-netv2/logs/k7-actual-updates-20261206.out`. Completion artifacts: `VERDICT.txt`, `STATUS`, `official/metrics.json`; failure also writes `FAILED`.
- Immutable deployment: `/vol/bitbucket/fr1226/porygon-ws-netv2/scripts/netv2_k7-codex-20261206`. Runner SHA256 `328f657f3dbdaf691a0d82476904832da3731718315e151b6d92b233748eb50f`; preregistration `b5aaef0f1f9e563e1f1b4cbfb51b0380c8adcaffd07ee71f94c24f2b4313c599`; launcher `7f7c0cecc1a12415343d010ff70c9d57c80ff8ffb2b43e2f7e74e1a2db66d138`. Per-run `MANIFEST.sha256` pins the copied continuing parent and frozen source files; `SHOWDOWN_SHA` pins the November pack.
- The pipeline is cluster-side and will finish without this session. It is capped at7200seconds for smoke and official combined. A mechanics pass does not imply better battle strength.

## Integrated verification

- Main merge `c52e9ed`: prescribed repository suite **322 passed,38 skipped,7 deselected** in117.35seconds; separate K7 tests **6 passed** in2.24seconds. The skipped/deselected cases include unavailable live-service/engine requirements. No test failures.
- At01:12:30UTC the remote smoke verdict was **MECHANICS-PASS**,44.31seconds on NVIDIAA16; official comparison was running. Parent SHA256 `ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3`; Showdown SHA `a78551b070769eb22e5261bb220d21153bf5788c`.
- In smoke all three requested batch bounds exceed the2,048trainingrows and therefore produce the same one-step update; heldout KL0.000229601 is identical, as expected. The first arm had substantial warmup overhead, so its15.61seconds versus0.31seconds for later arms is **not** an optimizer-speed comparison. Official replicates rotate arm order.
- Smoke's training sample had266validTera labels and **zero valid hidden-Tera labels**. This is a smoke sanity check, not a representative frequency estimate; it agrees with the previously audited target-censoring code.
- Full official metrics and verdict are still pending at this verification. The pipeline is autonomous; no monitoring agent or laptop loop is left behind.
# Parallel preparation after label parity — 2026-12-06

Bounded real-update/save/resume smoke registered in `scripts/netv2_dense_tera/TRAINING-SMOKE-PREREG.md` and frozen before execution. Script commit10b0562fa2b17cf81c5745d645a17ba680a9db6f; source is an isolated copy of the successful request-authoritative parity tree with only new smoke files added. Prepared run `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/dense-tera-training-smoke-20261206`; manifest SHA25637eae720c4c0b87a9e3f5338cbea8cf228a0c877523372afabeeb4a564f221ca. Three-CPU/one-GPU overlap step in existing datahost1566900, launchPID1663708, step name`nv2-tera-smoke`; thirty-minute driver cap. Results are `results/{STATUS,FAILED,VERDICT.txt,summary.json}` and per-arm initial/resumed logs. Root`FAILED` also records driver errors. The parent is K7's immutable continuing03935015913 with saved Adam; no smoke weights may seed the strength trial. Existing trainers/allocations/source remain unchanged.

Prelaunch validation:9focused smoke/transport tests passed; shell syntax and whitespace checks passed. Control initial Trainer startup confirmed the real mixed league and saved3,935,015,913step count. This is engineering validation, not playing strength. Full100M+5M per-arm training is NOT running. The draft `TRAINING-PLAN.md` records remaining pool snapshot, durable-stage-machine and fixed-n evaluation requirements.

Hydrogen Low completed a bounded inventory (53.99s); reviewed findings in `EVALUATION-READINESS.md`, raw report/usage under thesis data. Early-turn independent continuations remain unimplemented. The existing ExIt generator's selection occurs after finished games and excludes outcomes, so its selection cannot be copied unchanged for that study.

Integrated validation:331passed,38skipped,7deselected in110.77s (repository plus9focused smoke/transport tests). Control initial and resumed processes both passed exact model/Adam/counter restoration and their real updates. Treatment initial has started with dense aux labels. The final engineering verdict is still pending; do not claim a completed smoke or any strength gain.

Read-only pool metadata inventory found1333files, of which1303(29.30GiB) satisfy the parent-step cutoff or namedP3 anchor. `evidence/tera-parent-pool-catalog.json` records paths/sizes/mtimes and explicitly is NOT a frozen pool: no weights copied or hashed, nor proof of the exact historical live pool. A common archive is needed before trial arms; silently starting an empty league would change the training regime. No live file changed.

Final engineering result13:09UTC: `ENGINEERING-PASS; no strength claim`. All four initial/resumed processes passed: exact pre-update model/Adam/counters, one additional update, finite saved weights/optimizer state, correct arm flag, changed learned weights, and no guard/pool alarm. Control82037new decisions; treatment82035; total164072; total driver791.62seconds(~13.2minutes). Per-process wall times205.91/195.03seconds control and191.91/196.10treatment include startup/collection/update/save overhead. Small reduced-worker smoke is not production throughput or a strength comparison. Raw summary: `evidence/tera-training-smoke-summary.json`; thesis row`dense-tera-s2`.

`AUX-GRADIENT-NOTE.md` records a reviewed optimizer interaction: Tera CE averages valid labels; more difficult supervision changes gradients, and global clipping couples auxiliary and policy gradients. Logged norms from different smoke batches cannot establish a causal ratio or an Adam update-size ratio. No aux coefficient/optimizer changes were made. Full100M trial and early-turn continuation harness remain unstarted; the main trainers continue unchanged.
