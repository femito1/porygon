# Kimi K3.1 Pro Adversarial Council — Portfolio (2026-11-28, Orchestrator Synthesis)

- **Model / Runner:** 3 anonymous Kimi K3.1 Pro agents (`A`, `B`, `C`) spawned via `opencode run -m nvidia/kimi-k3.1-pro` (NVIDIA NIM), orthogonal research lenses (A: RL optimization/credit assignment; B: imperfect-info game theory/search/representation; C: systems/hidden-bottleneck contrarian).
- **Rounds:** R1 blind proposals (14 total: A1–A4, B1–B5, C1–C5) → R2 brutal cross-examination (28 critiques, 2 per proposal) → R3 honest rebuttal/revision (A: 2 revised, 2 withdrawn, adopted B1; B: 2 revised, 3 withdrawn, adopted A1; C: 2 revised, 3 withdrawn, adopted A1).
- **Final Top-Pick Vote (2–1 split, unanimous top 2):**
  - **Member A:** `B1` (consolidated with `C3`) — information-safe `lookahead2`
  - **Member B:** `B1` — information-safe `lookahead2`
  - **Member C:** `A1` (adopted, consolidated with `B5`/`C1`) — coherence-targeted PPO batch geometry
- **Token Usage (`BUDGET.tsv`):** **368,774 total tokens** (210,460 input / 31,805 output / 100,525 reasoning; 0 cost on NVIDIA NIM).
- **Citation Verification (`verify_citations.py` across all 9 round files):** **0 unknown row IDs**; all numeric flags verified by hand as benign window artifacts (e.g. `g9q-34` 49.8% from verdict text, `dg-08` 64.6% long-game column, `la2-len1` −3.0 ± 7.7 verdict text).

## Orchestrator Adversarial Code Checks (Verified Directly in `src/porygon/`)
1. **`src/porygon/lookahead2.py:81-113, 134-143` (B1/C3):** CONFIRMED. `solve_bayes` minimizes against `M_k` constructed with our true private `state.side_one` (unrevealed bench, moves, items, Tera), and `ref_value` line 142 takes worst-case `min` on opponent forced switches. Subtlety flagged by orchestrator: in 1-ply `lookahead2`, the root move is simultaneous (no turn-2 opponent adaptation yet), so the opponent's clairvoyance enters both through root equilibrium `y_k` (choosing lines that punish our hidden Tera/coverage/switches) and post-turn forced switch-ins; C3's `<0.65` surprise truncation was rightly stripped from Stage 1.
2. **`src/porygon/v2/train.py:555-596` (A1/B5/C1):** CONFIRMED. Mean accumulation over `--micro-batch` (`w = len(sub) / len(idx)`) and single `clip_grad_norm_(net.parameters(), args.max_grad_norm)` per full `batch_size` ALREADY exist in `train.py`. Therefore Stage 1 requires no invasive trainer rewrite. Also confirmed: `40,960 / 16,384 = 2.5` (C1/B5 bug caught in R2), whereas `batch=8,192` divides `40,960` cleanly (5 minibatches/epoch, 4×2048) and `batch=32,768` divides `327,680` cleanly (10 minibatches/epoch, 16×2048).
3. **`src/porygon/v2/model.py:397-401, 426-440` (A2/B2):** CONFIRMED. `mask_fainted` only masks attention keys ("their own tokens still update; unseen slots stay"), and line 437 computes `v_in = grad_scale(cat([field_t, mons_t.mean(1)], -1), value_trunk_grad)` — literally averaging all 12 Pokémon slots (including fainted & unseen) without even passing `own_act_tok` or `opp_act_tok` explicitly (whereas `policy_head` at line 428 passes `[cand, field_t, own_act_tok, opp_act_tok]`).

## Cross-Cutting Council Findings ("What Everyone Missed" in R2 — Mandatory Hygiene)
- **K0 — Decision-Level Counterfactual Error Decomposition (A + C, R2):** All members noticed that final game length (`<25 turns` vs `≥25 turns`, `dg-08` / `v2g4-16`) is a **post-outcome stratification** (endogenous to policy & outcome), and `la2-len1` (133 short pairs, −3.0 ± 7.7) is underpowered. Before launching large architectural forks, build a cheap fixed-turn, team-matched counterfactual replay diagnostic (fastenv state cloning) classifying lost-equity states into: (i) policy-logit error, (ii) candidate-leaf ranking error, (iii) opponent-model / private-leakage error, or (iv) irreducible uncertainty.
- **Measurement Floor & Power Calibration (B, R2):** G9q historically gained ~+2.0 h2h per 545–680M steps (`g9q-29`, `g9q-31`) with ~0.5× h2h→FP transfer. Therefore: (a) 30M–100M forks are only **harm screens**, never adoption proofs; (b) "no-harm" must NEVER authorize a 670M run; (c) decisive Stage 1 gates require **200M steps + 4,000–8,000 duplicate pairs** (`Δ ≥ +1.5 h2h`, lower 95% CI > 50%) plus an archived `cd@2030 vs cd@1350` positive control and non-FP generality suite.

---

## K1: Information-Set-Consistent `lookahead2` (Remove Opponent Clairvoyance)   [origin: B1 revised; C3 revised; adopted by A]   status: STAGE-0-READY
- **Council vote:** #1 pick of A and B; #2 pick of C.
- **Lever / generations:** search / gen9 first, then replicate in gen4.
- **Claim (falsifiable):** Removing the simulated opponent's clairvoyance of our unrevealed team/moves/item/Tera in `lookahead2` (`solve_bayes` + forced switches) improves search play at matched leaves and matched wall-clock time without training risk, and is the prerequisite for unlocking multi-ply search (`deepen` was flat in `ns-25`).
- **Mechanism:**
  - Construct the opponent's public information set `I_o` from public reveals (updating `I_o` immediately after any candidate move/switch/Tera on post-turn forced switches).
  - Compute opponent replies from an opponent-facing posterior over our hidden attributes `q(z | I_o)`, sharing/persisting the marginal reply policy `π_o(b | I_o) = Σ_z q(z | I_o) π_o(b | I_o, z)` across worlds with identical `I_o` (no independent per-step resampling).
  - Keep true sampled worlds for physics and our leaf evaluation; freeze `K=8`, `δ=0.0025`, depth 1, leaf net `cd@2030`, and RM+ solver. **Strip C3's `<0.65` surprise truncation** from Stage 1 (defer to Stage 2 depth-4 scaling).
- **Evidence:** `lookahead2.py:81-113, 142`; `ns-32` 61.60 vs `g9q-32` 60.8 (unpaired ~+0.8); `ns-20` +1.3 [−2.71, +5.31]; `ns-25` deepen 4× FLAT 51.72; Jaxcalibur's IS-pUCT +100–150 Elo; Session 1 P6 (untested).
- **Strongest R2 objections & R3 fixes:**
  - Activity (reply TV / action flips) ≠ strength; a poorly calibrated reverse posterior can beat clairvoyance on TV while losing games → **add mandatory held-out posterior calibration gate (`log-loss` + `ECE`) in Stage 0**.
  - Independent resampling creates an amnesiac opponent; root-static `I_o` misses post-action reveals → **persist one posterior per `I_o` and update `I_o` after candidate reveals**.
  - Equal-leaf vs equal-wall-clock confound → **report BOTH; require equal-leaf GO AND non-degrading equal-wall-clock deployment**.
- **Predicted effect vs Foul Play @200k:** A `+0.5..+2.0`, B `+0.25..+1.5`, C `+0.1..+1.5` → **median +0.85 pts** (1-ply repair; depth-4 upside unpriced). **P(pass):** 0.45.
- **Kill test:**
  - **Stage 0 (cheap offline gate, ~30 CPU-h + 4 T4-h, 2–3 eng days):** On 2,000–5,000 `cd@2030` decisions (plus gen4 sample) with 8 private-team counterfactuals per state: (i) incumbent reply TV > 0.05 on ≥ 5% of states (confirms live clairvoyance defect); (ii) repaired replies invariant to private permutations within `1e-6` under common random numbers; (iii) opponent-view posterior `q(z | I_o)` beats/matches incumbent static posterior on held-out hidden-attribute log-loss (≤ 1% worse or ≥ 2% better with reveal updates, ECE ≤ 0.02); (iv) root action flips on ≥ 3–5% of states. KILL on any failure.
  - **Stage 1 (benchmark slot, ~24–48 slot-h):** 1,000-pair harm screen vs `cd@1350` + `BC-P3`, then **4,000–8,000 duplicate pairs** across `cd@2030`, `cd@1350`, `BC-P3` at equal leaves + equal wall-clock sensitivity. GO iff equal-leaf `Δ ≥ +1.5 h2h` with lower 95% CI > 0 AND equal-wall-clock lower 95% CI > −1 (prefer > 0) AND no > 1-pt suite regression.
- **Scale-up if GO:** Confirm on fixed-200k Foul Play (1,000–4,000 games), deploy behind flag, replicate in gen4, THEN test depth-4 open-loop IS-pUCT + `<0.65` surprise truncation as a separate matched-leaf experiment.

## K2: Coherence-Targeted PPO Batch Geometry (Fixed `lr=7e-5`)   [origin: A1 revised; adopted by B & C; absorbs B5/C1]   status: STAGE-0-READY
- **Council vote:** #1 pick of C; #2 pick of A and B.
- **Lever / generations:** training/optimization / gen9 first, gen4 only after replication.
- **Claim (falsifiable):** Averaging gradients over larger PPO minibatches BEFORE `clip_grad_norm_(0.5)` breaks G9q's 2.7B-step plateau (`g9q-34`: 49.8% ± 1.8%) by repairing `dg-06`'s measured 100% gradient clipping (coef ~0.4) and 0.005 coherence (noise scale 2–7×10⁵ vs batch 4,096).
- **Mechanism & Remaining Council Disagreement (kept visible):**
  - All 3 members agree: **fixed `lr=7e-5` first** (NO bundled `√B` lr jump — C1's lr coupling was withdrawn as a RULE-BREAK!), exact mean accumulation over `micro_batch=2048` (`train.py:555-596`), `n_epochs=3`, legal integer minibatch counts.
  - **Unresolved disagreement between A (R3) vs B & C (R3):**
    - **Arm 2a (A's R3 revision):** `batch=8,192`, `rollout=40,960` (4×2048, exact 5 batches/epoch — changes batch ONLY, only 2× fewer optimizer steps, zero rollout-staleness change).
    - **Arm 2b (B & C's adopted A1):** `batch=32,768`, `rollout=327,680` (16×2048, exact 10 batches/epoch — moves 8× closer to noise scale, preserves 10 batches/epoch, but cuts optimizer steps 8×).
  - **Orchestrator resolution:** Stage 0 virtual-aggregation dose-response across `4,096 / 8,192 / 16,384 / 32,768 / 65,536` (including full 3-epoch reuse & PPO ratio-clip simulation) costs only **6–10 A40-h** and directly picks the single clean geometry with the best noise-MSE vs clipping reduction BEFORE launching a single RL fork!
- **Evidence:** `dg-06` (100% clipping, coef ~0.4, coherence ~0.005, noise scale 2–7×10⁵); `g9q-34` (49.8% ± 1.8% at 2.7B vs 2.03B); MissingNo.Zero 3M raw net 66.7% vs our 5.8M net 60.8% (`g9q-32`) rules out simple parameter count as first bottleneck.
- **Predicted effect vs Foul Play @200k:** A `0..+1.0`, B `+0.5..+2.0`, C `0..+1.5` → **median +0.75 pts** (zero remains genuinely plausible). **P(pass):** 0.40.
- **Kill test:**
  - **Stage 0 (~6–10 A40-h, 1 eng day):** Freeze 8–24 fresh rollouts, stream gradient dot products & squared norms across `4k/8k/16k/32k/65k` virtual batches replaying full 3-epoch minibatch geometry. GO only if chosen batch reduces gradient MSE vs full-rollout reference by ≥ 1.7× (at 8k) or ≥ 4× (at 32k), raises independent-half coherence (≥ 0.025 at 32k), and relaxes clipping (≤ 70–80% active or median coef ≥ 0.60); else KILL without rescuing with `lr`.
  - **Stage 1 (~75–85 A40-h for matched 200M treatment + control + 5M cooldowns):** Fork from latest uncooled G9q checkpoint. 100M screen (4,000–8,000 pairs) = harm screen only (KILL if upper 95% CI < 50%, instability, or clipping ≥ 90%). Decisive 200M gate (**8,000 duplicate pairs** + archived `cd@2030 vs cd@1350` positive control): GO iff `Δ ≥ +1.5 h2h` with lower 95% CI > 50% and ≤ 1-pt non-FP suite loss; else KILL.
- **Scale-up if GO:** Matched +300M–670M extension, fixed-200k FP confirmation (1,000–2,000 games), then separately factorial-test `lr` scaling or gen4 port.

## K3: Visibility-Aware Attention Critic Readout, Frozen Leaf-First   [origin: A2/B2 merged]   status: STAGE-0-READY
- **Council vote:** #3 pick of A and C; leaf-first alternate of B.
- **Lever / generations:** network/architecture (deployable value head) / both.
- **Claim (falsifiable):** Replacing uniform 12-slot `mons_t.mean(1)` (`model.py:437-440`) with `[field_t, own_active_t, opp_active_t, MaskedAttnPool(q, mons_t)]` improves candidate-leaf ranking and `lookahead2` strength even with the trunk & policy completely frozen.
- **Mechanism:** Freeze trunk + policy on `cd@2030`; train freshly initialized attention-pool critic vs freshly initialized mean-pool critic identically on battle-disjoint rollout outcomes (0/1 BCE). Mask fainted/padded keys while keeping unseen opponent tokens via visibility features. Swap ONLY the leaf evaluator inside `lookahead2` before ever touching PPO.
- **Evidence:** `model.py:397-401, 437-440` (verified: fainted & unseen slots averaged uniformly into value head; active tokens omitted from value input unlike `policy_head:428`).
- **Strongest R2 objections & R3 fixes:** Outcome Brier ≠ candidate-leaf ranking; correlated transitions overstate N; immediate PPO fork confounds value & policy → **battle-clustered bootstrap, add pairwise leaf-ranking accuracy against sampled rollout returns, and run frozen-policy `lookahead2` test FIRST**.
- **Predicted effect vs Foul Play @200k:** A `0..+1.25` (LA2), B `0..+0.75` (LA2), C `+0.3..+1.5` (LA2) → **median +0.65 pts** (search; raw PPO fork unpriced). **P(pass):** 0.35.
- **Kill test:**
  - **Stage 0 (~6–10 T4/A40-h on VM/A40, 2 eng days):** 2M battle-disjoint transitions from `cd@2030`. GO iff attention-pool beats freshly retrained mean-pool on game-bootstrapped outcome Brier (≥ 2% overall, CI > 0) AND pairwise candidate-leaf ranking accuracy against rollout returns (CI > 0).
  - **Stage 1 (~24–48 slot-h):** Frozen-policy `lookahead2` old vs new leaves over 4,000–8,000 duplicate pairs (equal leaves + equal wall time); GO iff `Δ ≥ +1.5 h2h`, lower 95% CI > 0. Only then run a 200M PPO fork.

## K4: Privileged Pre-Action Critic Control Variate (`P4` Hardened)   [origin: A3 revised; absorbs C2]   status: STAGE-0-READY (queued after K2 Stage 0)
- **Council vote:** #3 pick of B; revised backup of A; merged by C.
- **Lever / generations:** training/optimization / both.
- **Claim (falsifiable):** A training-only critic `V_priv(sg(trunk), z_opp)` conditioned on a strict whitelist of pre-action hidden opponent static attributes (NO current/future actions, NO future RNG) cuts score-weighted PPO gradient noise and raises independent-half coherence on frozen rollouts.
- **Mechanism:** Identically trained `V_pub` (kept for deployment/search) and `V_priv(sg(trunk), z_opp)` (used only for actor GAE advantages), with running public-RMS advantage scaling so effective lr does not silently shift. Zero actor-gradient leakage unit-tested.
- **Evidence:** `dg-06` (coherence 0.005); Session 1 P4 (never run).
- **Strongest R2 objections & R3 fixes:** "Unbiased" overstated under GAE+clipping; fixed offline RMS scalar goes stale; C2's "full simulator state" risked future leakage; relative 25% gain on 0.005 coherence is tiny → **strict pre-action whitelist, running RMS matching, require absolute coherence ≥ 0.010 (+0.005 abs) AND ≥ 20% independent-reference gradient MSE reduction**.
- **Predicted effect vs Foul Play @200k:** A `0..+0.75`, B `+0.3..+1.25`, C `0..+0.75` → **median +0.45 pts**. **P(pass):** 0.25.
- **Kill test:** **Stage 0 (~6–10 A40-h):** 2M battle-disjoint transitions, retrain both heads identically, measure paired score-weighted gradient MSE vs large-batch reference + absolute coherence + zero leakage. **Stage 1 (~75–85 A40-h):** 200M matched fork, 8,000 pairs, `Δ ≥ +1.5 h2h`, lower CI > 0.

## K5: Chronological Public-History Tokens (8 Events, Zero-Init Gated)   [origin: B4 revised]   status: QUEUED BEHIND K0/K1/K2
- **Lever / generations:** inputs/belief / gen9 first.
- **Claim (falsifiable):** Appending the last 8 chronologically ordered public events (turn, relative offset, side, species/slot, event type, move/switch, target, damage-fraction bin, faint, public reveals) via a zero-initialized gated projection improves opponent-next-action and return prediction on **unseen opponents** over both memoryless AND shuffled-history controls.
- **Strongest R2 objections & R3 fixes:** Underspecified grammar; self-play habit memorization; warm-start shock; 30M too short (`g9q-33`) → **exact ordered event schema, shuffled-history control, opponent/checkpoint-disjoint splits, zero-init gated projection, per-side routing verified to `1e-6`, ≥ 100–200M RL fork**.
- **Predicted effect vs Foul Play @200k:** median **+0.5 pts** (0..+1.25). **P(pass):** 0.30.
- **Kill test:** Stage 0 (≥ 1M transitions / ≥ 20k battles, opponent-disjoint): ordered history beats both observation-only AND shuffled-history by ≥ 1.5% next-action CE and ≥ 1% residual Brier (bootstrapped CIs > 0, ECE ≤ +0.005). Stage 1: 100–200M routed fork, 4,000–8,000 pairs.

## K6: Detached Recurrent Belief Read-Back (Unbundled)   [origin: C4 revised]   status: PARKED BEHIND K5
- Unbundled from C4's RULE-BREAK (removed `aux_tera` supervision, removed-item state, and `damage.py` coupling into separate future forks).
- Runs ONLY after K5's Stage 0 / encoder routing, scored strictly on **unrevealed** item/ability/move macro log-loss against a width-matched nonrecurrent baseline + legal history-shuffle control. Median forecast **+0.35 pts**.

## Withdrawn / Killed in Adversarial R2→R3 (Do NOT Fund)
- **`C1` (bundled `batch=16,384 + lr=1.4e-4`)** — WITHDRAWN (RULE-BREAK: bundled lr + illegal `40,960/16,384 = 2.5` minibatches/epoch; consolidated into K2).
- **`B5` (4×2048 = 16,384 arithmetic error)** — WITHDRAWN (consolidated into K2).
- **`C2` (unmatched privileged critic)** — WITHDRAWN (duplicated A3 without RMS matching or strict pre-action whitelist; merged into K4).
- **`A2` / `B2` (split critic-pooling arms)** — MERGED into K3 (A2 withdrew immediate PPO fork in favor of B2's frozen-trunk leaf-first sequence).
- **`B3` (24 mid-network matchup tokens)** — WITHDRAWN (circular Stage 0 probe, `45²/21² = 4.6×` attention cost in layers 3–4, missing cheap scalar-injection baseline).
- **`A4` (variance-targeted PFSP over 36% frozen pool)** — WITHDRAWN (invalid cumulative Beta posterior for nonstationary learner, speculative diagnosis, wasteful 16k-game purchase; only a free collector-log audit remains optional).
- **`C5` (function-preserving 4→8 layer depth expansion)** — WITHDRAWN (Stage 0 doesn't test capacity, 120M null is uninformative, MissingNo.Zero 3M raw net 66.7% argues parameter count isn't the first bottleneck).

---

## Immediate Parallel Execution Plan (Zero Risk to A30/G9q)
All four cheap **Stage 0 gates** can execute in parallel this week without touching G9q on the A30 or committing a multi-day RL fork prematurely:
1. **Data host / CPU (`K0` — ~1–2 eng days, ~10 CPU-h):** Build fixed-turn, team-matched counterfactual error decomposition on logged games (policy-logit vs leaf-ranking vs opponent-model vs uncertainty) + free audit of how much of G9q's 36% frozen pool is trivially beaten BC-P3.
2. **A40 (`K2` Stage 0 → `K4` Stage 0 — ~12–20 A40-h total, G9-P4 pauses & auto-resumes):** Run the 24-rollout virtual-batch gradient dose-response (`4k/8k/16k/32k/65k` with 3-epoch reuse & clipping) to pick `8k` vs `32k` cleanly (or kill `K2`); immediately follow with `K4`'s 2M-transition privileged-critic gradient-MSE/coherence gate.
3. **GPU Dojo VM T4 (`K3` Stage 0 — ~6–10 T4-h, 2 eng days):** Train freshly initialized attention-pool vs mean-pool critics on 2M battle-disjoint `cd@2030` transitions and test both game-bootstrapped Brier AND pairwise leaf-ranking accuracy.
4. **CPU + T4 (`K1` Stage 0 — ~30 CPU-h + 4 T4-h, 2–3 eng days):** Run the 2,000–5,000-state private-team permutation audit + held-out opponent-view posterior calibration check on `lookahead2`.

**Rule:** Promote ONLY mechanisms that clear their hard Stage 0 numerical gates into Stage 1 (A40 for K2/K4; Benchmark slot for K1/K3). Nothing touches A30/G9q until a Stage 1 winner beats matched control by `Δ ≥ +1.5 h2h` (lower 95% CI > 50% over 4,000–8,000 pairs) and confirms on fixed-200k Foul Play.
