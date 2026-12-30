# Astra's third decision, 2026-12-30 00:16Z: training speed

Word for word. It answers facts only (SPEED-FACTS.md); no recommendation of mine was given. What was done with it stands at the end.

---

# Decision — make training efficiency the next engineering priority

**Keep all registered strength experiments running. Start investigating training speed today.** I would give this one focused day initially, with a clear requirement for earning more time.

The public benchmark changes my assessment of how much faster this training could become. It does not establish that buying hardware or copying another training recipe would make us stronger.

## 1. Where the difference comes from

I checked the [published training report](https://gist.github.com/nickgreenquist/b90fb5160161446d280f2760620dd392) against our implementation.

| Measurement | Ours, measured | Published, unverified |
|---|---:|---:|
| Parameters | 5.81M | 10.5M |
| Sustained decisions/s | ~1,650 | 22,400–23,400 |
| Games/s | 29–34 | 593–620 |
| Battles in flight | 1,344 | 3,404 |
| Learner rows retained | 100% | ~51% |

There are two important corrections to the comparison.

- We learn from both players in self-play. They count one player's decisions and subsequently subsample them. Their throughput advantage is real, but the amount of learning per reported decision differs.
- Our frozen opponents are drawn uniformly from the frozen directory. Historically that includes 13 older versions and P3. The claim that one human imitation network plays a third of our games needs checking against the current directory.

Sources: `fastenv_v2.py:175–201,279–289`, `netv2_diversity/PREREG.md:9–11`, `netv2.env.v31:340,1459–1467`.

Our measured cycle spends roughly 14.5 seconds collecting and 10.3–12.4 learning. Even eliminating collection entirely leaves a ceiling of approximately 3,500–4,200 decisions/s at the current learner speed.

**Both halves need work.**

## 2. The first thing I would build

**Split historical opponents into two batches according to how many positions each needs evaluated.**

I found a specific inefficiency in our implementation.

Half of snapshot draws go to the four newest snapshots. The other half spread across approximately 2,440 versions. Our stacked inference pads every network to the number of rows required by the busiest network in its group.

Consequently, dozens of networks with one position each can be evaluated many times over.

Sources: `fastenv_v2.py:103–110,175–180`, `train.py:1275–1315`, `stacked.py:189–213`. I also checked the production base `2e03cc6`.

I simulated the existing draw rule 10,000 times per configuration. These are **estimates**, assuming every pool battle needs an action and the snapshots share an architecture.

| Workers ready together | Real snapshot rows | Current padded rows | Two batches |
|---|---:|---:|---:|
| 8 | 48 | 239 | 62 |
| 14 | 84 | 632 | 102 |
| 28 | 168 | 2,232 | 220 |

The actual distribution of ready workers is unknown. That is the first measurement.

### Before writing the optimization

Read existing, already copied TensorBoard records for 100 ordinary updates if available. The collector already records most of what we need (`fastenv_v2.py:316–355,464–469`).

Measure collection, opponent inference including loads, our inference, polling, draining, learner time, cache refills and errors. On a dedicated benchmark machine add real versus padded rows, the number of workers ready, and time spent loading networks separately.

**Stop this idea if opponent inference accounts for less than 10% of total training time.**

Otherwise implement the published two-group split. Sort by descending row count, choose the division minimizing total padded rows, and split only when saving at least 100 rows, 8% of the batch, with at least 12% existing padding and four networks. Preserve separate stack caches, original sampling order, per-network Tera visibility and all opponent draws.

Reuse `scripts/bench_stacked_opp.py` and `tests/test_v2_stacked_opp.py`.

### Acceptance rule

- Test actual mixed blind and sighted checkpoints. Maximum legal-logit difference 5 × 10⁻⁵ with TF32 disabled. Identical masks, row assignments and opponent draws. No new fallback or load errors.
- Run the complete trainer in alternating baseline–change–change–baseline blocks, each with 20 measured updates after warm-up, identical starting states and paired seeds.
- Require at least **10% faster overall**, with both comparisons gaining at least 5%. Count total decisions divided by elapsed time. Include memory and cache behaviour.
- Cap the initial GPU investigation at three dedicated hours. A small-worker benchmark alone cannot reject an improvement that depends on the 28-worker configuration.

At 10% faster, a 300M training stage saves approximately 4.6 hours on the main card.

## 3. The second priority

Profile the learner using `scripts/profile_v2_update.py`. Investigate batching its diagnostic transfers and reducing the numerous GPU synchronizations in `train.py:200–270,585–641`. Measure before changing anything.

I would defer the following.

| Proposal | Decision |
|---|---|
| Rust training simulator | Defer until simulator waiting demonstrably dominates. We already use batched binary Node communication. `pikanode` currently implements search position loading and continuation. |
| Actor–learner overlap | Keep disabled. Previously 1.38× faster, followed by a measured 46.0% drift result against its starting network. |
| BF16 alone | Defer. Our previous measured gain was 1.018×. |
| Advantage subsampling | Defer. Our minibatch advantage normalization differs from the published method. This changes the training algorithm and needs a strength experiment. |
| Shrinking the opponent pool | Reject as a speed shortcut. |
| Renting a 5090 | No request for money yet. |

Sources: `fastenv/js/host.js:1–18`, `rust/pikanode/src/lib.rs:375–426`, `actor_buffers.py:1–22`, `docs/thesis/results.md:265–268`, `runs.md:130–132`, `train.py:572–574`.

## 4. What happens to strength research

Keep **MAIN7085, TERAMATCH, SIZE and SIXTURNS** exactly as registered, including their existing priority and conditional follow-ups.

The [public OU report](https://gist.github.com/quinnda-hub/85a916b8525264edfc501f2dea773f1f) strengthens my interest in using policy information throughout search. We already sample neural policies at every future decision and use a root prior (`deep.py:208–218`, `deepplayer.py:54–61,96–97`). Their large gain was measured against an earlier full-information UCB baseline. It gives insufficient grounds to reopen our MCTS programme.

I would also leave the training position distribution unchanged until we have measured the new main network.

The current rating gap is **107.3 points**. Historical measurements suggest that even 25% faster training would add only approximately 0.75–1.5 raw Elo per week if the late learning curve continues (`TRANSFER-RESULT.md:7–25`). The larger prize is shortening every subsequent research cycle and making stronger architectures affordable.

## 5. Execution order

1. **Now:** extract the existing timing measurements offline. Verify the actual frozen pool composition.
2. **Today:** implement and test the two-batch optimization locally if the timing evidence supports it.
3. **First genuinely free dedicated GPU allocation:** benchmark it. Do not interrupt an existing experiment or share a machine with training or timed games.
4. **Next:** profile the learner and decide whether another engineering day is justified.
5. **At the next ordinary main-line restart:** adopt only validated improvements. Keep an immediate rollback path.

No change to the running bot, active training jobs, registered verdicts or spending.

I checked the repository and both public reports read-only. I have not measured the live padding distribution or profiled the GPU. The estimated padding savings could shrink substantially if very few workers are ready together.

---

# Carried out

**The claims checked.** The draw rule, the padding rule and the running commit (`2e03cc6`) are as Astra says. The frozen opponents too: the folder of the main training holds 14 networks, the imitation network P3 and 13 of our own versions between 52.5M and 2,995M decisions. SPEED-FACTS.md had said that a third of the games go against P3 alone; P3 gets about 2.5% of the games. Corrected there.

**Step 1, existing records** (`perf/col_*` of the main training, job 1604209; last 100 copied updates):

| Part of an update | Seconds of 25.4 |
|---|---:|
| Learning | 10.8 |
| Old opponents' networks | 7.9 |
| Collecting their rows | 1.6 |
| Our own network, playing | 1.4 |
| Waiting for the simulators and reading them | 1.9 |
| The rest | 1.8 |

The old opponents take 31% of the time; the limit for going on was 10%. About 55 networks act in every step (14 frozen, about 41 snapshots), 281 rows.

**What the 7.9 seconds are.** A regression over 3,022 updates (first differences) gives 72 ms +- 2 per network loaded from disk (47 per update: 3.3 s) and 1.1 ms +- 0.07 per network copied again into the stacked weights (1,342 per update: 1.5 s). About 3 s remain for the forwards, padding included. Two thirds of a load were random starting weights that the file overwrites at once (43 of 64 ms on the laptop).

**Step 2, built** as three switches of `--opp-fast` (`src/porygon/v2/fastpool.py`, `OppStack.bind(keep=True)`), off by default:

- `load`: the first file of a kind is a template, the next ones get their own parameters without drawing random ones (64 to 24 ms on the laptop),
- `slots`: a network that skips a step keeps its place in the stacked weights,
- `split`: Astra's two batches with Astra's limits (padded rows 836 to 395 in the replay).

Same networks, loads, rows and order; logits equal to the last bit for `load` and `slots` in the replay on the processor, within 1.6e-6 with `split`. Tests: `tests/test_v2_fastpool.py`.

**Step 3, on a graphics card** (`scripts/bench_opp_fast.py`, dove01's T4, 00:52Z to 00:57Z, nothing else on it; 119 real snapshots and the 14 frozen networks, the main training's draws, 60 measured steps a block, order A B C D D C B A):

| `--opp-fast` | ms a step | Blocks | Loading | Fills | Rows with padding (real: 279) | Whole training [E] |
|---|---:|---|---:|---:|---:|---:|
| off | 181.8 | 177.3, 186.2 | 81 | 14 | 801 | 1.00x |
| load | 121.9 | 123.5, 120.3 | 21 | 14 | 801 | 1.11x |
| load, slots | 137.0 | 143.3, 130.7 | 21 | 1 | 1,168 | 1.08x |
| all three | **90.9** | 88.0, 93.7 | 21 | 1 | 429 | **1.18x** |

The last column puts the measured share into the main training's update (7.8 of 25.4 s). The main training itself shows 164 ms a step on its A30. Kept slots pay only together with the split. The replay fills fewer slots than the main training (14 against 28 a step), so it does not overstate that part.

**Exactness** on 1,371 calls with blind and sighted networks, TF32 off: largest difference on legal actions 0 (load), 1.0e-5 (load, slots), 3.8e-5 (all); limit 5e-5. Same networks, loads, order and masks.

**The learner** (`scripts/bench_learner.py`, same T4, fp32, 2,048 rows a step): the card computes 2.976 of 2.984 s, so the waits Astra named cost nothing measurable. By kernels: matrix products 30%, attention 16% (12% of it backward), RMS norms 10%, copies 10%, additions 7%. Compiling the four transformer blocks: 499 and 505 ms to 460 and 462 ms a step, **1.087x**, the same loss to five digits. Not measured on an A30.

**For the main training** (commit `2e03cc6`): `scripts/netv2_sighted/fast-2e03cc6.patch`; the port passes the same tests and a small training from end to end. `scripts/netv2_sighted/py` takes that code (`src-fast`) when the file `FAST` exists; `--opp-fast-ab 20` then measures it in the first 320 updates of ordinary training (20 without, 40 with, 20 without, four times), and the third start with it in one job is without it again. Not switched on.

(Replaced on the same night after Astra's fourth decision: the measurement now judges itself and survives a change of job, see `DECISION-4.md`.)
