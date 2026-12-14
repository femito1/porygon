# Use Flash Attention with the learned matchup bias

The learner profile found 0.346 s in efficient attention backward
during a 2.739 s profiled A16 update. The model's 12-by-12 additive
matchup bias blocks the usual mask-free Flash Attention kernel.
Represent that bias in the dot product itself. Append the 12
matchup values to queries and the corresponding one-hot Pokémon
index to keys. Add one more coordinate for a finite key penalty
whose attention weight underflows to zero. Keep the original
attention scale and discard the added value coordinates.

Check the mathematical transformation first with float64 output
and input/parameter gradients on a fixture with masked keys.
Require maximum absolute error at most 10⁻¹². For the timing
comparison, isolate the projection and attention work from
changes to the rest of the network. Compare production float32
attention, BF16 attention with the existing additive bias, and
BF16 Flash Attention with the augmented coordinates. Use the
frozen 2.035B checkpoint, archived observation fixture, 8,192
transitions, one PPO epoch, 4,096 minibatches and 2,048
microbatches, with compiled damage in each case. Match initial
weights and seeds per timing block, warm each arm and rotate
the arm order across three blocks.

A candidate warrants a training-loop timing experiment if its
median paired update speed rises by at least 5%, the mean KL
relative to the float32 policy is at most 0.0001, and greedy
actions change on at most 1% of the 512 fixture samples. The
float64 check tests the reparameterization. The other two checks
measure the change introduced by BF16 and the GPU kernel.
