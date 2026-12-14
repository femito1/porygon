# Localized attention precision on the A16

BF16 inside the existing biased attention operator sped up the
8,192-transition learner update by **12.0%** across three paired
blocks. On 512 recorded observations, its mean policy KL against
float32 was 0.0000169. The greedy action agreed on every
observation. This clears the isolated-update gate for a full-size
comparison.

The learned-bias Flash Attention variant matched the float64
outputs and gradients to within **1.16 × 10⁻¹⁴**. On the A16 it
ran **4.1% slower** than float32 attention over the complete
update. Appending coordinates entails additional allocations and
data movement. The measurement does not isolate which cost
caused the slowdown.

Both treatments preserve the learned matchup bias. They change
precision inside attention while leaving the other parts of the
forward pass in their original precision. The profile measures one
PPO epoch on archived observation shapes. Full training throughput
and final strength still require measurement.

[Protocol](AUGMENTED-ATTENTION-PREREG.md)
· [Timing and numerical checks](evidence/augmented-attention/)
