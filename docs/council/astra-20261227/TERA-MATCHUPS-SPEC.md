**Build one experiment with both defensive Tera features together.** The question is whether giving the network the consequences of Terastallization explicitly makes it stronger at equal training cost. Keep every existing input and calculation unchanged.

## 1. Exact inputs

Add `tera_matchups=False` to the checkpoint configuration. Enable only for Gen 9 with damage features and own Tera visibility.

Return one additional FP32 tensor, `dmg["tera_matchups"]`, shape `[B,8,16]`. Rows correspond to the four ordinary moves followed by their four Tera versions.

Use the existing damage engine's outputs (`damage.py:811–824`). Define the two-component vector

`z = (min(expected damage / current HP, 2) / 2, P(KO))`

Both components are conditional on hitting. Keep accuracy separate as it is today.

| Columns | Feature |
|---|---|
| 0–3 | Incoming threat against us now |
| 4–7 | Incoming threat after our Tera |
| 8–9 | Our move against their current active |
| 10–11 | Our move against their possible Tera types, posterior mean |
| 12–13 | Expected damage and KO probability lost to their Tera |
| 14 | Incoming features valid |
| 15 | Outgoing features valid |

**Incoming.** For each possible opposing attack j use `pⱼ = move_p[j]`. Exclude padding, unsupported or status moves, and known exhausted moves. Use all 24 candidate slots. Their availability flag is unusable here (`encoder_v2.js:414–421`).

For each defensive state y, concatenate the two componentwise quantities

`maxⱼ(pⱼ zⱼ(y))` and `Σⱼ pⱼ zⱼ(y) / Σⱼ pⱼ`.

These describe plausible threats, without claiming to predict which attack they choose. Repeat this block on every legal Tera token, including status moves. Zero it on ordinary tokens. Hold the opposing attacker's current Tera state fixed.

**Outgoing.** For each legal damaging move, use the attacker state corresponding to its token. Let z₀ be its result against the current defender and zₜ its result against that defender after type t. Normalize the positive opponent `tera_p` entries into qₜ, excluding type zero.

Columns 8–13 are `z₀`, `Σₜ qₜ zₜ`, `Σₜ qₜ max(z₀ − zₜ, 0)`, respectively.

The last pair matters because a move that sometimes becomes useless can have the same mean as a dependable move. These quantities are conditional on their choosing Tera. Do not estimate the probability they choose it.

**Masking rules**

- No unique living active on either side, forced switch, wait, or no active means entirely zero features. Illegal or empty action rows are zero.
- Our Tera spent, unavailable, already activated, or own type unknown disables our Tera rows. Ordinary outgoing features still work from our actual state.
- Their Tera spent or already activated disables outgoing features. Incoming features still work against their actual state.
- Zero opposing move mass disables incoming. Zero opposing type mass or more than nine positive types disables outgoing. Count these cases in the audit. Never silently truncate a posterior.
- Each invalid block and its validity flag are zero. Never read auxiliary truth.

## 2. Damage implementation

Use a second `_calc` call with `[B,2,2,K]` attackers and `[B,2,10,K]` defenders (`damage.py:591–608,636–642`).

- Group 0 contains our current and newly Terastallized active against their current active plus nine possible Tera defenders.
- Group 1 contains their current active against our current and newly Terastallized active. Dead-pad unused rows.

For every new calculation, recompute effective defensive types, groundedness, grounded terrain modifiers, snow's Ice Defense bonus and sand's Rock Special Defense bonus. Rebuild affected `S5`, `eff_a` and `latt` fields. Keep original attacking types for STAB. Simply changing `tera_flag` in a packed row gives wrong answers (`damage.py:516–547`).

**Stellar** retains the original defensive typing, terrain and weather treatment. Set the Tera flag so Stellar attacks recognize a Terastallized target. For newly activated Stellar attackers use the existing first-use calculation, including Stellar Tera Blast. Suppress an affected block when the attacker is already Stellar because spent boosts are unobserved.

Preserve Levitate, Balloon and Magnet Rise. For this experiment suppress the block in Gravity or with positive defender Iron Ball probability. The existing immunity calculation does not fully handle those exceptions (`damage.py:761–783`). Hold items, abilities and other stats fixed across hypothetical changes.

## 3. Network and compatibility

One shared `mlp(16,32,256,zero_last=True)`. This adds **8,992 parameters**, calculated. Multiply its output by the OR of the two validity flags **after** the MLP, preventing learned biases from leaking into masked rows.

Add its eight outputs to the corresponding action embeddings immediately before attention (`model.py:385–398`). Leave monster tokens, move summaries, attention bias, heads and action masks unchanged.

Mirror this in `stacked.py:52–70,267–279`. Pass the configuration through both eager and compiled damage constructors (`model.py:199–201,303–315`). At `train.py:1173–1174`, share compiled damage functions only between matching configurations. Old pool networks must keep their old calculation and observation view.

Require exact starting logits and values against the original network in deterministic FP32. After making the new projection nonzero, check ordinary, stacked, trimmed, untrimmed, cached and resumed execution agree within 10⁻⁵ with TF32 off. Test changed hidden truth with identical observable inputs, slot permutations, posterior mixtures and every mask above.

## 4. Simulator acceptance test

I locally calibrated the existing engine against Showdown over **400 measured cases**, crossing untransformed and all 19 Tera types on both sides, using Tera Blast, Snorlax attacking Dragonite, neutral stats and no items. Across the 16 damage rolls, mean absolute damage error was 1.89 HP, maximum 7.30 HP. Immunities were correct throughout. Maximum near-threshold KO probability error was 2/16.

Before training, repeat this against the **new cells before aggregation**, in both orientations. Use Showdown's actual Terastallization and move-modification events, fresh state per roll, no critical hits, and all 16 rolls.

Add targeted fixtures for gaining and losing Flying, Earthquake, Levitate and Mold Breaker, Balloon, snow, sand, Electric and Misty Terrain, Freeze-Dry, ordinary and retained STAB, type immunities, Sash, Sturdy, fixed damage and status moves.

My required tolerances per supported fixture are

- Mean damage error ≤ max(3 HP, 4% of simulator mean).
- KO probability error ≤ 3/16 near the threshold. Exact within 10⁻⁶ for immunities and guaranteed/impossible KOs at least 8 HP beyond the roll range.
- Aggregated features within 10⁻⁵ of independently reducing the individual cells, including one-, two- and nine-type posteriors.

Any failure blocks training until explained and corrected. Keep the legacy outputs identical.

## 5. Registered training comparison

**Start both arms from uncooled `sight-300.pt`, 5,685,054,256 decisions, SHA prefix `a99f350ed3659e31`** (`netv2_size/PREREG.md:7`, `train.sh:9`). Reserve the cooled `7969697382c42b9d` for reference.

Control resumes unchanged. Treatment receives only the new features and projection. Preserve counters, EMA and AdamW in both. Migrate optimizer slots **by parameter name** because the decay groups change position (`model.py:249–255`, `train.py:1000–1019,1054–1056`). Initialize optimizer state only for new parameters. Give the EMA the identical initial new projection.

Use `netv2_sight/run_sight.sh:31–38,78–89` unchanged in both arms.

- FP32, eight workers × 48 battles, half self-play. Pool battles draw 67% frozen, 8% baseline, 25% snapshots.
- Identical initial SIGHT pool manifests through the starting step, independent subsequent pools, snapshots every 2.5M.
- Rollout 40,960, batch 4,096, microbatch 2,048, three epochs, constant LR 0.00007. No optimizer reset or renewed warm-up.
- Initialization seed 9123100. Both arms use 9123101 for the first stage, 9123102 for the second, 9123103 for cooldown. Add 100 per restart within a stage.

Run control first on gpuvm33, then treatment on the same card. Split each at +32M. Control finishes at +64M, then takes 5M cosine cooldown to LR 0.000007. Treatment gets the same measured main and cooldown time separately, projecting remaining decisions from its last 200 updates. Use SIZE's time accounting (`rate.py:17–30,52–65`). Require total training times within 5%, otherwise no verdict.

Estimated combined training time is **31.4 hours** at the historical measured 1,220 decisions/s (`timeline.md:240`), plus startup and checkpoint overhead.

## 6. Decision

Play the two cooled final policies directly, temperature 0.5, **20,000 fresh duplicate pairs**, seed 9130101, 50 shards × 400 pairs. Use November Gen 9 and the updated model loader. Alternate which policy occupies side A by shard and convert scores to treatment perspective. Score once. Use SIGHT's completeness and 1% void checks (`eval.sh:37–45`). A void experiment gets one replacement on seed 9130102.

D is treatment's mean pair score in percentage points above 50. The 95% half-width is `196 × sample SD(pair scores) / √20000`, estimated at ±0.45 from SIGHT.

| Outcome | Decision |
|---|---|
| D ≥ +1 and lower endpoint > 0 | ADVANCE to equal-thinking-time searched confirmation against P3 and G9P4, equally weighted. |
| Upper endpoint < +1 | CLOSED. Drop both features. |
| Otherwise | UNDECIDED. Archive without extending the run. |

Only a searched pass earns the Foul Play harm check and then an arena trial. Keep main sighted training independent throughout.

**My expectation is 0–1 raw point, with low confidence.** The network already receives much of the underlying information. This experiment tests whether explicitly computing the alternatives makes them substantially easier to learn.

I changed no files or cluster state. The simulator calibration covered the existing calculation, and the new path still needs validation. One training pair measures game uncertainty, leaving training-seed variation unresolved.
