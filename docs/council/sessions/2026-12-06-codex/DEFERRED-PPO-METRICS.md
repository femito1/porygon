# Reduce the synchronization cost of PPO metrics

Each diagnostic conversion from a GPU scalar to a Python number can
make the host wait for the device. The optional meter keeps detached
scalars until the end of an update, transfers them in groups of equal
dtype and device, and aggregates in the original order. PPO still
uses the same optimizer and loss branches. On CPU the new meter
reduced calls to `aten::_local_scalar_dense` from 1,360 to 1,182
and produced identical learner diagnostics, weights, and AdamW state.
The three small CPU timing pairs had a median speed ratio of 1.005.

## GPU comparison

Run five pairs of updates on the existing A16, with the order
alternated across pairs. Use the same initial weights, observation
samples, and Torch seed in each pair. Both paths first get one untimed
update and must agree exactly on metrics other than timing, optimizer
state, and model tensors. Use 40,960 transitions, three epochs,
minibatches of 4,096, microbatches of 2,048, no bf16, and the compiled
damage layer used by the trainer. Report each synchronized duration,
the median paired eager/deferred ratio, and hardware and software.
Keep the switch opt-in. A median ratio of at least 1.03 is enough to
justify a full training-loop timing test.

The fixture contains 554 exact first-person observations from archived
Gen 9 games and reproducibly synthetic training targets. It supports
an isolated update comparison, with separate measurements needed for
collection, evaluation and training end to end. The CPU check used
the 2.035B learner, 192 transitions, two epochs, minibatches of 64,
microbatches of 32, and the decoupled PPO mode to exercise that path.

[Comparison tool](../../../../scripts/compare_v2_update_metrics.py)
· [Fixture and CPU result](evidence/deferred-update-metrics/)
