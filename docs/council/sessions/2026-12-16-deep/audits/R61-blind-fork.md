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
