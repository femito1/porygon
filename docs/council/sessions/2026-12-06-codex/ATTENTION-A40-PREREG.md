# Time BF16 attention on the A40

The A16 result does not tell us the gain on the cards the main runs use.
Repeat the isolated full-size comparison on an idle A40 with the same code,
fixture, checkpoint (cooled G9q 2.035B) and settings: 40,960 transitions,
three epochs, minibatches of 4,096, microbatches of 2,048, compiled damage,
five paired timings after one untimed update of each kind.

Use the A16 limits: a median paired speedup of at least 5% and a mean
policy KL after a matched update of at most 0.0001, both read with float32
inference. A pass on speed and KL supports a matched training fork. It does
not change a live run by itself, because the effect of BF16 gradients on
strength over many updates is unmeasured.

An earlier test of BF16 for the whole network on the A40 gave a speed ratio
of 1.018 and was not adopted. This test changes the attention operator only.

[A16 result](AUGMENTED-ATTENTION-RESULT.md)
