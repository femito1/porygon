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

The first GPU step timed out during initialization without a timing
sample. The second reached parity checking and found a maximum
absolute model tensor difference of 1.49 × 10⁻⁸ from ordinary CUDA
execution. It stopped before the timing pairs. Repeat the parity
check with deterministic PyTorch kernels and cuBLAS workspace
configuration `:4096:8`. If exact parity passes, restore normal
PyTorch kernel selection and warm both paths again before timing.
Record the initialized cuBLAS configuration for the timing run.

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

## A16 result

The deferred meter improved the median paired update speed by
**0.07%**. The median durations were 38.336 seconds with eager
metrics and 38.307 seconds with deferred metrics. All five paired
ratios were between 1.00069 and 1.00158. The deterministic check
matched learner metrics, model tensors and optimizer state exactly.
The timed runs used compiled damage without fallbacks and restored
normal PyTorch kernel selection.

The result falls below the registered 3% threshold for a
training-loop timing test. We removed the experimental flag from
the trainer and pinned the benchmark code for reproduction.
The GPU evidence records the CUDA runtime, driver, Slurm step and
both timing sequences.

[Comparison tool and experimental implementation](https://github.com/femito1/porygon/tree/5c3ba20)
· [CPU and GPU evidence](evidence/deferred-update-metrics/)

## Learner profile

A separate A16 profile used the same learner, compiled damage,
8,192 transitions, and one epoch. The warmed update took 2.625 s.
Profiling perturbed that to 2.739 s. Individual PyTorch operator
self-device times included 0.370 s for matrix multiplication,
0.346 s for efficient attention backward, 0.267 s for copies,
and 0.178 s for RMSNorm backward. These measurements point to
device computation and tensor movement as places to investigate.

The CPU profiler recorded 2.114 s in 290 stream synchronizations.
That host time includes waiting for preceding GPU kernels, so it
cannot be added to the GPU operator times or treated as avoidable
logging overhead. The paired timing comparison above directly
estimates the benefit of removing those metric transfers.

[Profile and runner](evidence/deferred-update-metrics/profile/)
