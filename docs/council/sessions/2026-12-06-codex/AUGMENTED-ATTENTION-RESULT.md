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

## Full-size follow-up protocol

Repeat the float32 and BF16 biased-attention pair at the production
learner shape of 40,960 transitions and three epochs. Use five
paired timings, matching initial weights and random seeds.
Compare the policies again with float32 inference after one
matched warm-up update to distinguish the effect of changing
training arithmetic from the inference precision difference.
Use the same 512 fixture observations for the numerical check.
A paired speed gain of at least 5% and post-update mean policy
KL at most 0.0001 would warrant an end-to-end collector and
learner comparison.
