# R61: Codex attacks BLIND's verdict and designs the training fork (2026-12-18). My check of each claim

Prompt and answer: scratchpad `cx/R61.md`, `cx/R61-out.md` (Codex CLI, read-only, ephemeral). Codex is not law; each claim below was checked against code or data.

## Part A: the verdict

| Codex's claim | My check | Holds? |
|---|---|---|
| Thresholds pass: second-run lower +1.67 > +1, to the end +1.35 > 0, failures 26/2,998 = 0.87% < 10% | score output; 25 + 1 failed of 2,998 | yes |
| The run to the end compares FREE's pick with MIX's *top* move where MIX does not search, not with the network's mixture that PREREG.md:8 names (measure.py:80, score.py:17) | measure.py:80 `mix = max(seen, ...)`, used in the third run at :83; score.py:17 uses the mixture only for the first and second runs | **yes, a deviation from the registration** |
| It "can inflate the gain", example with the top move at 96% | **Measured, negligible.** On the 587 blind roots where MIX does not search, the top move holds on average **99.78%** of the prior. Since a move's value lies in [0, 1], top minus mixture is at most (1 − p_top), i.e. **≤ 0.22 hundredths** per root on average, with no critic used. The second run gives it as −0.0016 [−0.0029, −0.0004]. To the end, FREE minus top is +2.01 [+1.42, +2.58] on those roots; taking off the worst case still leaves the lower bound above +1.2. The 96% example is far from these positions. | the bias is real but too small to matter; **no rerun needed**, REAL stands |
| Seeds 1, 2, 3 independent; candidates share draws within a run; bootstrap over games | measure.py:73-83 (`look(1/2/3, …)`); score.py:27-38 | yes |
| A world counts only if every candidate scored; NaN terminal rows would not count as failures | deep.py, score.py:33 drops NaN; all 908 blind rows have an end value | yes, no effect here |
| 30.6% describes reconstructed ordinary move requests with ≥ 2 legal actions, ≤ 3 per game, forced replacements excluded | measure.py:54, :67 (`r["move"] and len(menu) >= 2`) | yes: the write-up says "decisions" and is corrected to say so |
| Strongest innocent explanation: real advantage only against the simulated replies (G9q/P4 underplaying the punish of a surprise Tera or switch); importer faults shared by all runs | as registered under "What it cannot show" | yes, and games decide: FPFREE, TRIAL 2, the fork's outside match |

## Part B: the fork

| Codex's claim | My check | Holds? |
|---|---|---|
| Expected PPO gradient of a rare action's logit is scaled by its probability; exploration with logged μ and importance weights restores the same expectation (rank 2 does not remove the cause) | Standard: E_μ[(π/μ)∇log π(a)·A] = Σ π(a)∇log π(a)A. Mei et al. 2020 (softmax policy gradient's plateau: escape time ∝ 1/π(a)) | **yes, and this is the mechanism the fork tests** |
| A self-play root generator already exists: terminal.py plays raw-network games and plays chosen moves to the end from the TRUE battle (`real=True`) | terminal.py:60-115, host.js:163-167 (`world` with `real`, asserts the Rust simulator) | yes; the "fast=False" Showdown fallback Codex mentions does not exist for `real` (host.js:165 asserts pika): to be built or the refusals counted |
| Rank 3 (all-action critic KL) is the family of the closed soft ExIt | docs/netsearch/P2-EXIT-SOFT-PREREG.md:10 | yes, rank 3 dropped |
| Budget: 1 root per 4,096 steps, 6.6%, ~1,500 sps | estimate only; one root per 4,096 steps gives ~15,600 roots in 64M steps, against ~640,000 incidental rare-action samples in PPO over the same steps | arithmetic right, but **thin**: generate roots on a separate allocation instead (no cost to the learner, many more roots) |
| Primary test 4,096 seat-swapped pairs per arm against Foul Play | FPFREE: 1,008 games in ~11 h on 30 CPUs. 2 × 8,192 games ≈ 180 h | **not affordable as primary**; outsiders P3/P4 (cheap, in-process) primary, Foul Play smaller and secondary |
| Paired terminal labels keep the critic out of the new loss, but the fork can learn to exploit the frozen self-play opponent | true by construction | yes, the outside match decides |

## R62: Codex attacks my draft (scripts/netv2_rare/PREREG-DRAFT.md). My check of each claim

| Codex's claim | My check | Holds? / what I did |
|---|---|---|
| P3 is in G9q's frozen opponent pool, so P3 is not an outsider; make P4 primary | G9q's `pool/frozen/` holds `P3-g9-s2.pt` (listed on the cluster 12-18); P4 is BC on a later data freeze (scripts/netv2_p4/PREREG.txt:7), not in the pool | **yes**: P4 primary, P3 diagnostic |
| 20,000 P4 pairs per arm give ±0.69 points (SD of a pair difference 0.50) | ±1.96 x 50/√20000 = ±0.69 | arithmetic yes; adopted |
| Collapse guards of G9q: entropy floor 0.50, ptop 0.60 | train.py guards; G9q now ent 0.63, ptop 0.40 (train.log 12-18 02:36) | yes; the draft's 0.30 replaced by 0.50 |
| `real=True` needs the live game (host deletes finished games), terminal.py samples roots by Bernoulli, so replay the prefix | my generator takes the root and runs both searches while the game is live at that decision, then the game goes on (roots.py) | not needed for roots.py |
| A first-choice refusal can retry and still score; mark such pairs invalid | deep.py `log` gives per move [worlds that ended, worlds that refused the first choice] | yes: the loader drops any row with a refusal or an unfinished battle (rare.py) |
| Selection by the critic changes the objective to critic-chosen rare moves; measure what it buys against uniform rare picks on the same roots | true by construction | adopted: `--pick uniform`, same seed → same root positions |
| Loss u²/(2κ) − Δu instead of tanh: gradient −Δ at the start, restores toward u = κΔ (the log-odds shift of KL-regularised improvement) | d/du = u/κ − Δ: −Δ at u = 0, zero at u = κΔ; tanh saturates and never pulls back | **yes, adopted** (κ = 2); unit-tested (tests/test_v2_rare.py) |
| C from the gradient norm ratio, B = 256 | train.py logs diag/rare_gnorm, rare_gnorm_ppo, rare_cos on the first minibatch of each measured update | adopted: the smoke sets C |
| Rows without `drop_seed` get no id dropout (model.py) | model.py `_drop_masks`: `seed is None` → no masks | yes: label rows carry no drop_seed, like S's stored logits |
| Damage features are computed by the model when not given | model.py: `dmg is None` → `self.damage_features(obs)` | yes |
| Observation view: own-Tera flag of S decides the packed fields | S's `own_tera_visible` is None, so PackedHost runs with own_tera False and no v21_view applies | yes, no mismatch |
| host.js and fastenv encode with the same `encodeFields`; byte-equal on 849 rows (Codex's local probe) | not rerun by me; tests/test_fastenv_parity.py exists | taken as Codex's probe; the smoke compares the loss at u = 0 |
| Pin the uncooled checkpoint at ~5.39B as S for both arms and the labels; 64M steps each, one after the other on the A40 while G9P4 is parked (22-25 A40 hours) | S = G9q `ckpt_05385020676.pt`, copied to `council/rare-20261218/S-ckpt.pt` (sha 90743d7f…), loads with `porygon.v2.model.load` | adopted |
| Throughput 0.5-2 s per root, 65,536 rows in 11-46 h | measured: 51 kept roots from 64 games in 119 s on one CPU (~1,500 per hour per process) | Codex too slow by ~3x; 6 processes on the A16 started 12-18 02:59Z (seeds 101-106, 20,000 games each) |

## R63: Codex reviews the code (commit 4da0259). My check of each finding

| Codex's finding | My check | Holds? / what I did |
|---|---|---|
| 1. `args.seed + 1` crashes when G9q's launch has no `--seed` | train.py: G9q's stored args have `seed: None` | yes; fixed (`None` passes through) in 4cc2039; run_fork.sh also passes a fixed `--seed` |
| 2. The Rust import drops `side.totalFainted`, which Supreme Overlord, Last Respects and Revival Blessing read | rust/pikanode/position.js has no `totalFainted`; Showdown reads it at abilities.ts:4733, moves.ts:10098 | **yes**, not fixed: only those effects, a and b start from the same state, so it is label noise and not a lean toward a; recorded as a limit |
| 3. The calibration formula is off by C if measured at C ≠ 1 (the probe measured C x gradient) | train.py probe: `p.grad − g_ppo` after `(C · loss).backward()` | yes in general; run_fork.sh calibrates at C = 1, where it was right. Now logged unweighted (÷ C) in both trees, so any C works |
| 4. A crashed generator still writes DONE (bare `wait`); the loader trusted the stored Δ and the file's own K, net and pick | gen.sh; rare.py | **yes**: gen.sh waits on each process and counts failures; rare.py recomputes Δ from the results (test writes a wrong stored Δ on purpose); new freeze.sh copies complete lines only and rejects files whose config is not net S, `--pick critic`, `--pairs 8`; run_fork.sh checks the frozen copies' sha |
| 5. Roots skew toward games long enough to reach the drawn turn; a draw of 30 can root at 31; critic and uniform keep different sets when the critic picks b | roots.py:63-86 | yes; inherent to "one root per game at a random turn"; the comparator is read on roots both kept; recorded |
| 6. BF16 can move the starting gap | G9q runs `--no-bf16` (stored args), so amp is off; labels' d₀ from deep.evaluate in fp32 | not applicable to this recipe |
| Root is the focal seat's live joint decision; both actions in its mask; hidden traps can refuse one (Arena Trap) and the loader drops logged refusals; 7 of 8 finished pairs dropped by the K check; sampled-world and real playouts leave the live game and `gens[i]` untouched | rare.py drop reasons; deep.py | consistent with my reading; no change |

## R64: Codex reviews the launch (run_fork.sh, PREREG.md, freeze.sh, score.py). My check of each finding

| Codex's finding | My check | Holds? / what I did |
|---|---|---|
| 1. An early stop (guard trip, signal) still writes final_model.pt; the launcher checked only its size; a retry could reuse an old pool or skip on an old final.pt | 24c633f train.py:1294 (guard: stop, final_model.pt, GUARD_TRIPPED), :1424 (final on exit); `checkpoint()` stores counters | **yes**: run_fork.sh now requires exit 0, no GUARD_TRIPPED, and final counters in [S0 + N, S0 + N + one rollout); an earlier attempt is moved aside and restarts from S with a fresh pool copy; finals published read-only by tmp + mv; ARMS_DONE last |
| 2. Each arm adds its own snapshots to its pool (--snapshot-every 2.5M), so opponents diverge; the launcher only checked that pool-pinned exists | G9q's recipe has snapshot_every 2.5e6 | yes; kept (it is G9q's self-play pool, part of the treatment), said so in PREREG.md; pinned pool now checked against POOL_MANIFEST.txt and the 14 frozen nets before each arm |
| 3. The 08:45Z graceful-stop signal does not reach a trainer started from INLINE; Slurm's hard end still applies; no `g9p4-parked` file exists | netv2.env nv2_pause runs INLINE synchronously; `runs/g9/g9p4-parked` absent, `runs/g9/MODE` = g9p4 (checked 12-18) | yes: each trainer now gets `--max-hours` up to 12-20 07:30Z (it then saves and stops; an early stop is no endpoint); INLINE_CMD will call `bash run_fork.sh` |
| 4. Calibration accepted 5 samples, 3-decimal norms, `nan` as 0, a failed trainer, and an existing C.txt unchecked | run_fork.sh awk | yes: norms logged with 6 significant digits; needs ≥ 10 updates with finite positive norms and a clean calibration trainer; C.txt value checked |
| 5. max_hours defaults to unlimited (G9q 70.5); other omitted flags default to G9q's values; resume restores weights, optimizer, counters, EMA; at S0 lr 7e-5, KL weight 0, critic warm-up over; eval threshold 1e12 never builds the evaluator, no websocket needed | consistent with the stored args and 24c633f train.py:1305 | yes; `--max-hours` set (see 3) |
| 6. h2h: same pair seeds align teams and the first simulator randomness across arms; the interval is right; the scorer accepted any 20,000 pairs | spd_h2h.py docstring; score.py | yes: score.py now scores exactly pairs 0..N−1 and says NOT COMPLETE if any is missing in either arm |
| 7. The trainer's glob could load files outside LABELS.txt | run_fork.sh | yes: run_fork.sh fails unless labels-frozen holds exactly the listed files |
