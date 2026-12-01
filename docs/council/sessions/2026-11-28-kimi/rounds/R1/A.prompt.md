# Porygon Adversarial Council — Round 1: Independent Proposals (Member A)

**TOKEN BUDGET RULE (CRITICAL):** Your internal reasoning and final answer share a hard 16,384-token cap. Keep internal thinking brief and crisp (under ~3,000 reasoning tokens — do NOT over-deliberate in scratchpad) so you begin writing your markdown answer promptly and finish all 4 proposals cleanly without truncation.

**EXECUTION RULE (CRITICAL):** Do NOT invoke any tools (no shell, no file reads, no web search). All verified repository facts, code details, Session 1 verdicts, and `results.csv` rows you need are already embedded below. Answer directly in ONE complete, rigorous response. Do not modify any file.

You are **Member A** on a 3-member adversarial research council (Members A, B, C; you cannot see the others in Round 1).
**Your research lens:** First-Principles RL, Optimization & Self-Play Dynamics Theorist.
Your mandate: diagnose WHY G9q plateaued at 2.7B steps (g9q-34: 49.8% vs cd@2030), WHY MissingNo.Zero hits 66.7% raw vs Foul Play with a 3M-param PPO net while our 5.8M net stalls at 60.8%, and WHY dg-06 found 100% global-norm gradient clipping (coef ~0.4) and policy-gradient minibatch coherence ~0.005 (50-170x below critical batch size). Focus ruthlessly on optimization, batch/lr/clip/loss geometry, value/advantage estimation, critic pooling (mons_t.mean(1)), plasticity loss, exploration, self-play non-stationarity, and league/opponent-mix mechanics. Propose the sharpest, highest-EV steps to break the raw-net ceiling toward world-#1 strength.

**Objective:** Propose the highest-value, highest-cleverness concrete steps to make Porygon the **best Pokémon Showdown random-battle bot in the world** (gen9 primary, gen4 validation bed) — breaking past our current 2.7B-step plateau (`g9q-34`, ~60.8% raw / 61.6% lookahead2 vs Foul Play @200k) and closing the gap to world #1 (Jaxcalibur, ~75–78% vs Foul Play / 2557 Elo).

**Strict Rules:**
- Obey EVERY hard rule in the Dossier (general strength only, no Foul Play exploitation/GPL code, no Jaxcalibur training data, pre-registerable one-change-at-a-time or cleanly factored experiments, realistic Imperial Slurm / GPU Dojo compute).
- Do NOT re-propose closed/failed rows without naming the exact row id and explaining the concrete mechanistic difference that the earlier test did not cover.
- Cite exact row ids (e.g. `g9q-34`, `dg-06`, `ns-25`) for every factual claim about our results. Separate measured facts from inferences ("I infer...").
- No hand-wavy boilerplate. Every proposal must have a concrete mechanism grounded in our actual architecture/code, an honest quantitative effect range, realistic cost, and a **sharp, cheap kill test** (preferably an offline/CPU/short-fork gate BEFORE burning multi-day GPU runs) with explicit `n` and numerical GO/KILL rule.

**Output format — ONLY the following markdown, nothing else:**
- 4 to 5 proposals, ranked by expected value per unit of cost (`gain × P(pass) / cost`).
- IDs: `A1`, `A2`, ...
- Keep each proposal tight and concrete (~350–450 words; total response ≤ 2,600 words).

```markdown
## A<n>: <crisp title>
- lever: <search | network/architecture | training/optimization | inputs/belief | data/league | infra/throughput | other>
- generations: <gen9 | gen4 | both>
- mechanism: <exact technical change in Porygon's code/math, and WHY it raises general strength vs Foul Play AND strong nets/humans>
- evidence for: <our exact row ids + competitor/literature evidence>
- evidence against / prior attempts: <row ids it might overlap with, and why this differs mechanistically>
- predicted effect: <points vs Foul Play @200k (range), and why>
- cost: <GPU-hours + device, CPU-hours, engineering days, risk to G9q>
- kill test: <CHEAPEST falsifiable pre-registerable gate: Stage 0 offline/diagnostic if possible, then Stage 1 arms, harness, n pairs, exact GO/KILL threshold, cost>
- scale-up if GO: <exact next step and cost>
- failure modes / confounds: <how this could fail or mislead>
```

End with ONE line:
`MEMBER A TOP PICK: <id> — <one crisp sentence why>.`

---
# Porygon Research Dossier — Shared Ground Truth (2026-11-28)

All facts below are verified from the repository as of 2026-11-28. Every factual claim about our results cites a row id in `docs/thesis/data/results.csv`. Separate measured facts from your inferences ("I infer...").

## 1. The Goal & World-Best Benchmarks
Be the strongest Pokémon Showdown random-battle bot in the world in **gen9** (primary) and **gen4** (secondary, validation bed).
- **World #1 bar — Jaxcalibur** (closed source, Aug 2026; `jaxcalibur.github.io`, `docs/council/evidence/literature-report.md` §1):
  - Gen9 ladder peak **2557 Elo / 95.3 GXE** vs Foul Play's **2341 Elo / 88 GXE** (implies ≈ **75–78% vs Foul Play** [estimate from Elo]); 5–3 vs #1 human MichaelderBeste2.
  - Raw 8.5M-param transformer net alone ≈ **2400 Elo** (~60–65% vs FP? Actually +59 Elo over FP 2341 ≈ ~58–62% vs FP, or ~65% depending on pool); **test-time search adds +100–150 Elo** on top!
  - Architecture: 8.5M params, pre-RMSNorm transformer, per-token-type FFNs ("position-based MoE"), ~61 tokens: 1 field + 2 active + 5 move (+Struggle) + 6 own + 6 opp + **16 history tokens** (last 16 moves/switch-ins) + **24 matchup tokens injected mid-network** (damage calcs for 6 own × 4 opp using fresh first-half set predictions).
  - Training: pure self-play PPO (no human data, no search during training), undiscounted 0/1 rewards, GAE, entropy + zero-avoiding KL(u||π), BCE win-prob value, aux heads (item/ability/moves/Tera — **item & ability predictions carried across turns as recurrent belief** — plus opponent next action). ~100M games (~2.5–5B decisions) in ~1 week on 1 H100 using a **pure JAX Battle simulator** (~165 games/s, ~4–8k decisions/s incl. learning).
  - Search (test time only): **open-loop IS-pUCT** with simultaneous-move regret+prior selection `π(s,a) ∝ max(Q-V,0) + c_puct·P/√N`, **depth 4 (~2 full turns)**, **20,480 rollouts over 32 worlds** (sampled from net's own aux predictions) in a few seconds on GPU. Information-set hashing for our nodes (shared across worlds, 10 HP bins), per-world nodes for opponent; **opponent search truncated after our "surprising" moves** (unrevealed switch or <65% likelihood from opponent's perspective) so simulated opponent cannot leak our private info/Tera.
- **Second bar — MissingNo.Zero** (Nick Greenquist, Nov 2026; `github.com/nickgreenquist/missingno-zero`, `literature-report.md` §2.1):
  - **~3M-param PPO net** (smaller than our 5.8M!), **NO human data**, **NO search in gen9**, trained on **real Showdown** via poke-env (~1.2–2.3k steps/s, 800M → 1.8B steps, ~$280–350).
  - **gen9 raw net: 66.7% ± 1.7 vs Foul Play** (3,000 games; #1 gen9 ladder 2421 Elo on 2026-11-07).
  - **gen4 raw net: 61.6% [59.4, 63.7]**, **gen4 + search: 67.5% [65.4, 69.5]** (2,000 games; 700M steps). Note: Foul Play ran at laptop-core iteration count (not strictly identical to our 200k fixed yardstick, same order).
  - Lessons: both sides of self-play trained; margin-gated search (−6.8 → +1.6 pts, overrule rate 72.8% → 8.5%); fixed value-gradient swamping in their architecture; train on current month's randbats sets.
- **Other notable bots** (`literature-report.md` §2.2):
  - **ps-ppo** (MIT): field + 12 mon + separated actor/critic CLS tokens, 51-bin distributional value, >250M steps in 2 days on RTX 3090.
  - **PokeCHAD V3**: #1 on `pkmn.bot` gen9 randbats (1572 Elo), 18M training games.
  - **4thLesson** (PokéAgent Challenge): SynRL-V2 + Kron optimizer + AID activation (mitigating plasticity loss).
  - **PokeJAX** (arXiv 2603.12145): LLM-translated JAX Showdown, 15.2M PPO sps (no public code).
  - **vjeux/pokemon-showdown-rs**: Rust 1-to-1 gen9 randbats port (~50 battles/s single-threaded, parity WIP).
- **Our Yardstick:** Foul Play (`8f541f8`) at a **FIXED 200k MCTS iterations/state**. Score depends on FP's budget: **−3.2 pts per 4× FP budget** (`fpc-04`: raw cd@805 scores 61.3 / 57.8 / 54.9% at 50k / ~210k / 800k iters).

## 2. Where Porygon Stands Today (2026-11-28) — CRITICAL NEW PLATEAU
| Bot | vs Foul Play @ fixed 200k | Row IDs |
|---|---|---|
| gen9 benchmark bot: `lookahead2` (1-ply net-valued, K=8, δ=0.0025) on `G9q-cd@2030M` | **61.60 [58.80, 64.40]** | `ns-32`, `ns-31` |
| gen9 raw net `G9q-cd@2030M` (T=0.5, no search) | **60.8 [57.9, 63.7]** | `g9q-32` |
| gen4 incumbent: poke-engine MCTS (4×1s, K=4) + fitted leaf eval + v1@500M prior | **59.50 [56.69, 62.31]** (and 58.25 [56.26, 60.24] in `ns-36`) | `fp4-12`, `ns-36` |
| gen4 raw v2 net `R1b-F-cd@640M` (T=0.5) | **59.85 [56.90, 62.80]** (paired Δ +0.35 [−3.57, +4.27]) | `v2g4-16`, `v2g4-17` |
| gen4 `lookahead2` on `R1b-F-cd@640M` (δ=0.0025) | **58.58 [56.54, 60.61]** (paired Δ vs incumbent +0.33 [−2.56, +3.21], KEEP incumbent; beat raw net 52.28 [50.27, 54.28] in `ns-35`) | `ns-35`, `ns-37`, `ns-38` |

**MAJOR BREAKING RESULT — G9q HAS PLATEAUED (`g9q-34`, 2026-11-27):**
- Prior trajectory (each +550–700M steps beat the previous):
  - `cd@805 vs cd@605`: **52.46%** (`g9q-21`)
  - `cd@1350 vs cd@805`: **52.05% [50.45, 53.62]** (`g9q-29`)
  - `cd@2030 vs cd@1350`: **51.99% [50.40, 53.56]** (`g9q-31`)
  - vs FP: 58.8 / 57.8 / 59.1 (time-based) / 60.8 (fixed 200k) for cd@605 / 805 / 1350 / 2030 (`g9q-17`, `g9q-24`, `g9q-30`, `g9q-32`).
- **YESTERDAY (`g9q-34`, 2026-11-27): `G9q-cd@2700` vs `G9q-cd@2030` = 49.8% ± 1.8% over 1,200 pairs** (FUTILITY in both directions: forward MUE 47.09 [43.47, 50.91] at look 3; reverse MUE 50.41 [48.57, 52.37] at 1,200 pairs). F2700 withdrawn; `cd@2030` stays deployment net. G9q is now at 2.857B steps on the A30 with the same constant lr `7e-5`. **Simply running G9q longer on this recipe is no longer yielding measurable gains!**

**Persistent Structural Weakness — Short Games (<25 turns):**
- gen9 vs FP: `cd@805` **48.4%** (<25t) vs **62.9%** (≥25t) (`dg-01`); `cd@1350` **51.3%** vs **63.0%** (`dg-07`); `cd@2030` **53.4% [48.1, 58.6]** vs **64.6% [60.9, 68.2]** (`dg-08`).
- gen4 vs FP: raw `R1b-F-cd@640M` **51.5%** (<25t) vs **62.8%** (≥25t) (`v2g4-16`), whereas our gen4 search incumbent is **57.1%** (<25t) vs **60.3%** (≥25t) (`fp4-12`)!
- Self-play has ZERO length slope; vs BC-P3 we are *stronger* in short games (74.6–76.1% <30t vs 63.5–67.2% >40t). Only against a search bot do we bleed short games!
- Lookahead2's gain over raw net vs FP is small (+1.3 [−2.7, +5.3], `ns-20`; +0.8 unpaired `ns-32` vs `g9q-32`) and **absent in short games** (`la2-len1`: short −3.0 ± 7.7; short minus long −5.9)!
- In-process loss-pattern correlates (`docs/council/evidence/loss-patterns-report.md`):
  - P8: setting up at <50% HP while slower (3.5% of setups; losses 5.1% vs wins 1.8%; OLS assoc ≈ 1.6 pts; KO'd same turn on 7.3% of setups).
  - P3s: resisted attack when neutral ≥70% BP move exists (3.5% vs BC 2.7%; OLS assoc ≈ 0.9 pt).
  - P4: staying in while Choice-locked into resisted/immune/status move (30.7% of opps; OLS assoc ≈ 0.45 pt).
  - Failed-move blunders (~2× BC-P3 rate: status into immune/sub 4.7% vs 1.9%, Sub behind Sub/≤25% HP 9.2% vs 5.1%, heal at full HP 3.9% vs 2.5%; <0.5 pt total).

## 3. Exact Current Architecture, Code & Training Recipe
**Network v2 (`src/porygon/v2/model.py`):**
- Production config (`netv2.env`): `d_model=256`, **`n_layers=4`**, `n_heads=8`, **`ffn_mult=1`** (FFN hidden dim = 256, NOT 2× or 4×!), `d_move=128`, `pair_hidden=32`, `value_hidden=256`, `id_dropout=0.1`, `qk_norm=True`, `mask_fainted=True`, `value_trunk_grad=1.0`. Trainable params: **5,809,977 (gen9)** / 5,702,969 (gen4). fp32 + TF32.
- Tokens (21 in gen9): 1 field + 6 own mons + 6 opp mons + 4 active moves + 4 active Tera-moves. **NO history tokens. NO recurrent belief state.**
- Damage features (`src/porygon/v2/damage.py`): table-driven expected damage/P(KO)/accuracy/speed using posterior marginals (MAE vs poke-engine 0.90% gen9 / 0.33% gen4). Pairwise `pair` [B, 12, 12, 3] injects additive attention bias across all layers/heads via `pair_mlp`. Known unmodelled mechanics (`damage.py:76-87`): Substitute, Orichalcum Pulse / Hadron Engine, Tera Shell, Ice Face, Grassy Terrain halving Earthquake, Counter/Mirror Coat, order-dependent doubling, Illusion, Facade burn exemption, etc.
- Value head (`model.py:437-440`): `v_in = grad_scale(cat([field_t, mons_t.mean(1)], -1), value_trunk_grad)` — note `mons_t.mean(1)` averages ALL 12 mon tokens (including fainted/unseen slots) uniformly, with no attention pooling or separate critic trunk/CLS! `value = tanh(win_logit / 2)`.
- Policy head (`model.py:426-434`): pointer MLP over `[cand, field_t, own_act_tok, opp_act_tok]`.
- Aux heads (`model.py:447-480`): opp `item`, `ability`, `tera`, `moves`, `unseen`, `opp_action` (55 classes, soft CE against opponent's policy). Note: aux predictions are **NOT fed back** into damage features or next turn's observation!

**Known Encoder Spec v2.1 Gaps (`fastenv/js/encoder_v2.js:27-42`):**
1. Own pre-Tera types are 0 until Terastallize (tested as P1 `g9q-33` at 30M steps: 50.65 [49.65, 51.65], PARK).
2. `aux_tera` target is `-1` unless opponent Terastallized (never supervised before Tera!).
3. Removed opponent items (Knocked Off / consumed) are encoded as *unknown* (full posterior) instead of "removed/empty".
4. `weather_elapsed` is always ~0 (poke-env resets start turn on `[upkeep]`).
5. Opponent set posterior uses only revealed species/moves/item/ability/Tera from the October set library (no damage-roll evidence, no turn-by-turn history).

**Training Recipe (`src/porygon/v2/train.py`, G9q):**
- Init: BC-P3 on gen9 human replays (rated ≥1500, exact inputlog re-simulation). KL anchor 0.1 decayed to 0 at 50M.
- Collector: fastenv in-process Showdown, strictly on-policy (`--no-overlap`), 28 workers × 48 battles on A30. Throughput ≈ **1.6–2.0k steps/s** (update ≈ 50% of wall time).
- Rollout: **40,960 transitions**, `n_epochs=3`, `batch_size=4096` (accum over `micro_batch=2048`), `gamma=0.9999`, `gae_lambda=0.754`, `clip_range=0.1`, `lr=7e-5` constant, `ent_coef=0.01`, `zero_avoid_coef=0.003`, `vf_coef=0.5` (BCE on clipped `(λ-return+1)/2`, no value clip), `aux_coef=0.1`, `weight_decay=0.01`, `max_grad_norm=0.5`.
- Opponents: ~49% self-play, 36% frozen (BC-P3 + `--frozen-best`), 10% snapshots (every 2.5M), 5% baseline.
- Deployment nets: 5M-step cosine cooldown (`lr × 0.1`, entropy floor 0.35), evaluated at `T=0.5`.
- **CRITICAL UNTESTED DIAGNOSTIC (`dg-06`):**
  - Value trunk gradient is only **3–4%** of policy trunk gradient (NOT swamping like MissingNo.Zero's 50×).
  - **Global-norm gradient clipping (`max_grad_norm 0.5`) is active in 100% of minibatches (clipping coef ≈ 0.4)!**
  - **Policy-gradient minibatch coherence ≈ 0.005** (implies critical batch / gradient noise scale ≈ **2–7 × 10⁵ transitions vs our batch size 4,096** — ~50–170× below noise scale!).

**Search (`src/porygon/lookahead2.py`, `deepen.py`):**
- `lookahead2`: K=8 worlds from `search.convert` (which DOES use speed + damage evidence), 1-ply joint actions via `poke-engine`, leaves scored by v2 net (`LeafEncoder`), forced opp switch = worst-for-us `min`, our forced switch = direct net leaf, zero-sum Bayesian game solved by RM+ (`solve_bayes`) where **simulated opponent knows our exact private team & Tera**, margin gate `δ=0.0025`. ~0.5–0.9 s/decision on 11 workers (~1.6–1.7k leaves, 1 batched GPU forward).
- `deepen`: selective best-first deepening on top of `lookahead2`, 4× extra leaves (D4 vs D1) = **51.72 [49.16, 54.40]** (`ns-25`) ⇒ FLAT!

## 4. What Has Been Tried & Closed (DO NOT RE-PROPOSE WITHOUT A SPECIFIC NEW MECHANISM)
- **Deeper / bigger search (as tried):**
  - v1-net leaves/root games (`s4-*`, `fpr-*`); root PUCT / more worlds / RM in poke-engine (`fpr-302877`, `-303472`, `-307076`);
  - V3 (v2 GPU net inside MCTS: `ns-12` failed throughput gate at 7,465 vs 35,300 leaves/s on T4; leaf inference caps ~2k leaves/decision);
  - NNUE 154k-param CPU student on poke-engine State features (`ns-16/17` failed Gate 1);
  - `deepen` 4× selective deepening on lookahead2 (`ns-25` 51.72 FLAT, `ns-21` FUTILITY).
- **ExIt-LA2 (search → net):**
  - Hard-gated LA2 played policy (`ns-27` 48.17, `ns-28` 48.14 HARMFUL);
  - Soft completed-Q target on same 120k positions (Session 1 P2: `ns-33` 50.20 vs control, `ns-34` 50.09 vs parent ⇒ **NO-GO, closed in both forms**).
- **Inputs tested in Session 1:**
  - P1 own pre-Tera visibility at 30M steps (`g9q-33`: 50.65 [49.65, 51.65] ⇒ **PARK**; longer fork or bundled spec-fidelity branch not ruled out);
  - P5 Step 0 speed-order + `unlocked` posterior filter (`dg-09`, 2026-11-28: item TV ≥ 0.1 on 1.485% < 2%, next-race log-loss +0.00375 nats with lower 95% −0.00043 ⇒ **KILL**).
- **Recipe arms (one change each, cooled vs cooled):**
  - Wang power-law lr anneal G9r (`g9q-04/05`); GAE λ=0.5 G9t (`g9q-09/10`, worse); linear entropy schedule G9qent (`g9q-22`); bf16 (`g9q-20`, 1.018×); EMA weights (`v2g9-18`); actor-stream overlap (`v2g9-21`, drifted to 46.0).
- **Capacity / data / league:**
  - 2× wider **BC** net = BC-P4 (`bn-01`: 50.13, data-limited at 12M decisions; **never tried under RL!**);
  - Higher-rated human BC init P4 (`bc-15`, `g9q-28`: head start washed out by 245M, 50.5 [49.1, 51.9]);
  - **Exploitability / league check (`ns-30`)**: 100M-step RL exploiter trained ONLY against frozen `cd@1350` scored **50.47 [49.05, 51.90]** against it! ⇒ No easy blind spot a 100M PPO agent finds against our net.
  - Seed variance at matched steps < ~2 pts (`g9q-18/19`).
- **Untested items from Session 1 Portfolio (2026-11-24):**
  - P4: Privileged-team control-variate critic `V_priv(sg(trunk), z_opp)` (offline Stage 0 ready, never run).
  - P6: Opponent-view reply prior in `lookahead2` (offline comparison first, never run).
  - P7: Reveal-aware leaves (parked).
  - F1 removed-item state, F2 `aux_tera` supervision, F3 `weather_elapsed`, F4 damage-feature fidelity, F5 stratified world sampling.
- **Withdrawn in Session 1 R3:** colder temp T<0.5 (A2), search sparring partners in fastenv (A3), root reply-mixture (A4), colder pool opponents (B3), MC action-diff residual (B4), bilateral forced switches (C2), Rust IS-MCTS + CUDA-graph leaf server (C4), damage-feature NNUE (C5).

## 5. Resources, Power & Hard Rules
**Compute (Imperial Slurm + GPU Dojo VM):**
- A30 (30 CPUs): G9q main gen9 run (2.857B steps, 1,569 sps).
- A40 (10 CPUs): G9-P4 keep-alive (1.135B steps, 1,562 sps) — **free for a training fork / new run once an offline gate passes!**
- T4 (10 CPUs): R1b-F gen4 v2 (773M steps, 388 sps).
- Data host (A16, 8 CPUs): replay crawler; in-process h2h ≈ 5k games/CPU-h (3,400 games in 15 min).
- Benchmark slot (24 CPUs + T4): 1,000 raw-net FP games ≈ 2 h; 1,000 lookahead2 FP games ≈ 6 h.
- GPU Dojo VM: 1 T4, 4 vCPU, ≈ 88 free GPU-h (good for in-process h2h ≈ 25k games/h or offline probes).
- Shared disk is tight (keep artifacts small). Thesis runs to Sept 2027.

**Statistical Power Rules:**
- h2h → Foul Play transfer ≈ 0.5× (`g9q-21..32`), so +1 pt vs FP ≈ +2 pts in-process h2h.
- 4,000 in-process duplicate pairs resolve ≈ ±1.1 h2h; 1,000 Showdown pairs resolve ≈ ±3 pts (confirmations/headlines only).
- Observation changes MUST use per-side encoder routing so frozen/snapshot opponents keep the encoder they were trained on.

**Hard Rules (violating ANY disqualifies a proposal):**
1. **General strength only:** NEVER model or exploit Foul Play's decision rule; gains must hold against other opponents too.
2. **No Jaxcalibur distillation/training data** (challenge games for evaluation only). Human replays only rated ≥1500.
3. **Foul Play is GPL-3.0:** NEVER copy its code. `poke-engine` and `ps-ppo` are MIT and usable.
4. **Pre-register** question & decision rule before data, change one thing at a time (or justify clean ablations), 95% CIs from duplicate pairs, sequential tests for internal go/no-go only, fixed-n for headlines.
5. **Never release a GPU allocation**; cluster-side pipelines; no heavy compute on laptop/login node.

