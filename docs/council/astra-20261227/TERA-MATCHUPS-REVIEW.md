**Verdict — hold training for a short correction pass.** The architecture, feature definitions and checkpoint migration are sound. I found three damage errors that can reverse KO predictions, one unsupported transformation, and two launch safeguards that need attention.

[gif: carefully inspecting a circuit board with a magnifying glass]

## Required before training

**1. Correct Tera Blast's choice of attacking stat.**  
`damage.py:819–825`, Showdown `data/moves.ts:19225–19227`, `sim/pokemon.ts:617–655`.

Showdown compares Attack and Special Attack with stat stages applied, before item, ability and burn modifiers. The implementation compares modified stats.

I measured burned Dragonite using Tera Flying Tera Blast against Blissey. The new feature predicts 80.5 HP, Showdown gives 213.19 HP. At 188 HP the respective KO probabilities are zero and one.

Pass the raw stats into the new calculation and compare `floor(raw × stage multiplier)` for the category decision. Apply the normal damage modifiers afterward. Add burned Dragonite and a Choice item that reverses the apparent stat ordering to the simulator fixtures.

**2. Implement Grassy Terrain's Ground-move reduction.**  
`damage.py:754–757,958–970`, Showdown `data/moves.ts:7695–7703`.

My Excadrill Earthquake against grounded Heatran under Grassy Terrain produced **463.5 versus 234.5 HP**, reversing the full-health KO.

Apply the terrain's half-power modifier to Earthquake, Bulldoze and Magnitude against grounded defenders before the Tera minimum-power rule. Test gaining and losing Flying, including Mold Breaker and Tera Ground. Leave the legacy calculation alone.

**3. Remove the Fur Coat exclusion.**  
`damage.py:182,873–891`, `simcheck.py:24,200–201`.

I disagree that the common error before and after Tera makes this harmless. In my Mold Breaker Excadrill versus Alolan Persian fixture at 252 HP:

| Defender | Feature | Showdown |
|---|---:|---:|
| Original | 82.69 | 164.12 |
| Tera Poison | 165.38 | 328.25 |

The feature misses the guaranteed KO created by Terastallization. All 64 previously excluded comparisons also failed in my rerun.

Remove Fur Coat's Defense multiplier when the attacker ignores it, in the new calculation only. Restore the excluded fixture to the acceptance test.

**4. Mask unsupported form-changing transformations.**  
`damage.py:677–694,809–818`, Showdown `sim/battle-actions.ts:2005–2012`.

I measured Stellar Terapagos using Tera Starstorm against Tera Ghost. The feature predicts immunity, Showdown gives 189.88 HP. Hearthflame Ogerpon's newly activated Tera Ivy Cudgel produced 240.75 versus 362 HP.

My original fixed-abilities assumption overlooks these transformations. For this experiment, suppress the affected hypothetical blocks involving Terapagos or Ogerpon changing form. Count those exclusions. Do not build a general form-change simulator.

**5. Guard compiled pool loading.**  
`train.py:1158–1170,1190–1197`, `model.py:308–312`.

I reproduced an `AttributeError` with the treatment actor and an old `use_damage=False` opponent loaded before the legacy compiled function exists. `compile_damage()` returns without setting `_damage_compiled`. The trainer catches the error as a failed load and substitutes uniform play. Control accepts the same opponent.

Return immediately from `_share_damage` when `net.damage is None`. Add this case to the mixed-pool test. Verify the pinned pool's configurations and require zero unexpected uniform substitutions. I have not established that the actual pool contains such a checkpoint.

**6. Enforce the specified GPU acceptance gate.**  
`audit.py:51–86,105–106`, `tests/test_tera_matchups_train.py:87–116`.

The audit currently succeeds below 10⁻⁴ despite the specified 10⁻⁵ limit. Its CUDA option never calls `compile_damage()`. The compilation test uses CPU `aot_eager`.

Require ≤10⁻⁵ with TF32 disabled, including actual CUDA compilation, both architectures, mixed stacked opponents and a nonzero projection. Check that compilation actually remains enabled after the calls. Then rehearse a real PPO update, save and resume, using the intended production settings. Record peak memory and steady collection/update speed for both arms.

## What I would keep

- The eight action rows, sixteen columns, posterior weighting, validity masks and zero-initialized projection.
- The separate simulator calculation. The rounding and power corrections are justified.
- The independent reduction tests using verified single cells.
- The AdamW migration by name and EMA initialization in `upgrade.py:22–46`.
- The original training budget, equal-time rule and raw evaluation decision. No additional experimental arms.

I independently reran the simulator suite and reproduced **2,681 cells, 19,127 accepted comparisons and 64 excluded failures**. Fourteen additional local checks passed. All four legacy damage outputs matched `2e03cc6` exactly across nine test scenes. Moving the active slots and changing auxiliary truth left the new features unchanged in my checks.

One inexpensive improvement is to preserve the CPU random-number state around construction of the new MLP (`model.py:245–247`). I confirmed that construction currently advances the treatment's random stream. This reduces unnecessary differences between arms, although matching seeds cannot eliminate training variance.

**Proceed once these corrections and the GPU rehearsal pass.** I would spend no further time extending the damage engine before this comparison.

I made no edits and ran nothing on the cluster. The installed training tree, actual checkpoint and pool, CUDA behaviour and future experiment drivers remain unverified.
