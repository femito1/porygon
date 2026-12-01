# K2 Stage 0 — PPO batch geometry at fixed weights

Pre-registered 2026-11-28 before any of the statistics below were computed.
Council session 2026-11-28-kimi, item K2. No trainer is paused. A PASS here does not start a fork.

## Question
At the frozen G9q-cd@2030 weights, with the learning rate held at 7e-5 and no optimizer step, does raising the PPO batch from 4,096 to 8,192, or to 32,768, reduce leave-one-out policy-gradient error, raise the cosine of disjoint batches, and relax global-norm clipping?

## Data
Checkpoint `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`, md5 `55940b3f79245514c8444bf57972487c`.

Code snapshot `src-24c633f` via `bin/py-src-24c633f`. Fastenv pack `ps-2026-11`. Eight fresh on-policy self-play rollouts. The collector is asked for 40,960 transitions. Seed `8281101`. Three fastenv workers. Pool, frozen, and baseline shares are zero, the same self-play setup as the dg-06 probe.

If a collection returns more than 40,960 transitions, advantages are computed on the whole collection and the first 40,960 rows are kept. Fewer than 40,960 is a harness failure.

The checkpoint's stored recipe is checked before any rollout. It must be fastenv, no overlap, no bf16, not decoupled, no distill, batch 4,096, micro-batch 2,048, rollout 40,960, 3 epochs, lr 7e-5, max grad norm 0.5, clip range 0.1, and a KL-anchor coefficient of 0 at the stored step. Any mismatch is a harness failure. The learning rate is read only for that check. It is never used.

## Procedure
The policy term is `pg - ent_coef * entropy + zero_avoid_coef * za`. The total term adds `vf_coef * value + aux_coef * aux`. Advantages are normalised over the batch being differentiated. Micro-batches of 2,048 are accumulated with weight `len(micro) / len(batch)`, the same accumulation as `ppo_update`.

The full-rollout reference is one policy gradient of all 40,960 rows of that rollout. A batch gradient is never compared with the reference of its own rollout. The reference for rollout i is the mean of the other rollouts' full-rollout policy gradients, so a larger subset of rollout i cannot look better merely by sharing rows with the target.

Three epochs. Each epoch is one shuffle from PCG64 with seed `8281101 + 10007 * rollout_index + epoch`. Only full batches are kept. The tail is dropped. The sizes are 4,096, 8,192, 16,384, and 32,768. A 40,960-row rollout holds ten, five, two, and one of those batches, and the 16,384 and 32,768 tails are 8,192 rows. 16,384 is reported and is not an arm. 65,536 is not measured: it does not fit in one rollout, and joining two rollouts would normalise advantages across independent games.

Each policy gradient is mapped by one fixed subsampled randomized Hadamard transform before any distance or cosine is computed. The vector is padded with zeros to the next power of two, multiplied by a Rademacher diagonal from PCG64 seed `8281101`, transformed with the unnormalized Walsh-Hadamard, restricted to 4,096 seeded coordinates, and divided by `sqrt(4096)`. Clipping uses the exact total-term L2 norm, not the projection. The coefficient is `min(1, 0.5 / (|TOT| + 1e-6))`.

Relative MSE of a batch is `||g - ref||^2 / ||ref||^2` in that projected space. For each rollout the batch summary is the median over its batches from all three epochs. The reported ratio is the median across rollouts of (median MSE at 4,096) / (median MSE at the larger size). The three epochs reshuffle one rollout. They are not three independent samples, and no standard error is divided by `sqrt(3)`.

Disjoint-batch cosine at 4,096 and 8,192 pairs batch 0 with 1, 2 with 3, and so on, inside a single epoch, in the projected space. The reported value is the median over those pairs. At 32,768 a rollout holds one batch, so the cosine is the median over every unordered pair of rollouts, using the epoch-0 batch only.

A one-rollout import check may run first, collecting 2,048 transitions and differentiating them once. Its output is `smoke.json`. It is not an input to the decision.

## Decision
`DECISION: FAILED` if the harness does not measure the question. These are not a scientific kill:

- the recipe check fails, the checkpoint md5 differs, or the GPU name contains `A30`
- an exception, or fewer than 8 kept rollouts
- the median leave-one-out reference norm is not greater than `1e-8`
- fewer than 8 batches, or a non-finite gate input, at 4,096, 8,192, or 32,768
- fewer than 16 disjoint pairs at 4,096 or at 8,192, or fewer than 15 cross-rollout pairs at 32,768
- fewer than 6 rollouts have a finite MSE ratio for an arm

Otherwise an arm passes only when every one of its clauses holds.

Arm 8,192, which would keep the rollout at 40,960:

- MSE ratio at least 1.87
- median disjoint cosine at least the 4,096 median plus 0.005
- clip share at most 0.80, or median clip coefficient at least 0.50

Arm 32,768. This measurement uses one 32,768 batch inside a 40,960 rollout. It is not a 327,680-row rollout:

- MSE ratio at least 4.4
- median cross-rollout cosine at least 0.025
- clip share at most 0.70, or median clip coefficient at least 0.60

The portfolio's 1.7 and 4 are raised by 10 percent because the error and the cosine are computed in the 4,096-dimensional projection. The 8,192 clip-coefficient bar is 0.50 because a two-fold average of the already published dg-06 coefficient of about 0.40 lands near 0.57, and 0.50 sits under that prediction. The 32,768 bar stays at 0.60.

If both arms pass, the result is `PASS-32768` when the 32,768 median cosine is at least the 8,192 median cosine and the 32,768 clip share is at most the 8,192 clip share. Otherwise it is `PASS-8192`. If only one arm passes, that arm is the result. If neither passes, the result is `KILL`.

## Code
The decision is `verdict` in `scripts/netv2_k2/decide.py`, md5 `c745bd40cce6aeade21fd48640a297e7`. The projection is `scripts/netv2_k2/project.py`, md5 `bc3ea7220e58dc88c999ba24baf8c12e`. The probe is `scripts/netv2_k2/k2_batch_probe.py`, md5 `9b1d6d9528a3a92a555c7069374cae0c`. The driver refuses to start if any of these, or this file, has a different md5.

## What this does not do
It does not step an optimizer, change a learning rate, or start a training fork. It does not touch the A30 run. It does not pause the A40 run. It shares the data-host GPU only for this measurement. It does not include frozen-pool or baseline opponents. It does not measure a 65,536 batch. A PASS does not authorise Stage 1.
