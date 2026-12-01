# K4 Stage 0 pre-registration

Privileged pre-action critic against a fresh public critic, on frozen cd@2030.
This file is written before any gradient MSE, coherence, or head-fit statistic.
The pins below are the code that is allowed to compute them.

Checkpoint: `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`,
md5 `55940b3f79245514c8444bf57972487c`.

Pins: `k4_decide.py` `1ec11b18317c53678c759106f8f9909e`,
`k4_heads.py` `76e6d4d1cdd3212d4da7eba9c9a6cc33`,
`k4_run.py` `02fa6198d5688a2848d34ec1ca9c203b`,
`k4_teams.js` `1cc6c797e954c61533f1a8154bff2a7b`.

## The question

The portfolio's gate, and the only one, is this. Fit a public critic and a
privileged critic on the same 2,000,000 battle-disjoint frozen transitions.
On fresh rollouts, score the frozen policy with each critic's advantages.
GO only if all of the following hold. Otherwise KILL.

- Held-out score-gradient MSE falls by at least 20 percent, and the
  battle-bootstrap 95 percent lower bound on that reduction is above 0.
- Privileged coherence is at least 0.010, the absolute improvement over the
  public critic is at least 0.005, and the bootstrap lower bound on that
  improvement is above 0.
- No privileged parameter receives an actor gradient. A leak is FAILED, not KILL.

Slack on every threshold is 1e-12. A count, a leak, or a sample that cannot
support the comparison is FAILED. FAILED is not a scientific KILL and does
not authorise Stage 1 either.

The adopted note also named a 20 percent drop in predicted critical batch.
That quantity is not in the portfolio's kill line. It is not computed, and it
cannot be added after a number exists.

## Critics

Neither head is the checkpoint value head, and neither is a K3 head.
The trunk and the policy stay at the checkpoint during the fit. Their
features are detached numpy arrays. Neither optimizer holds a trunk parameter.

The public head reads `cat(field, mean of the 12 mon tokens)`, the production
value input. It does not take a keep mask and it does not see the opponent's
set. The privileged head reads that same vector plus the opponent's static
set. The set is the opponent only, in team-list order, 6 mons by 8 ids:
species, item, ability, four moves, tera. Ids are `aux.teamIds`. The tera
embedding has 19 rows because those ids run from 0 through 18. The other four
embeddings use `VOCAB_SIZES`. Each id is embedded in 16 dimensions. The module
names are `species`, `item`, `ability`, `move`, and `tera`.

Both towers are Linear, GELU, Linear, GELU, Linear to one logit.
Initialisation is `torch.manual_seed(8281601)`, public head first, then the
privileged head, PyTorch defaults. The modules are moved to the device before
AdamW is constructed.

The fit target is the terminal label `(win + 1) / 2` for that seat. It is not
a GAE target and the checkpoint critic is not a teacher. Loss is
binary cross-entropy with logits. AdamW learning rate 7e-5, betas
(0.9, 0.999), epsilon 1e-8, weight decay 0.01 on every rank-2 parameter
including the embeddings and 0 on the rest, gradient clip 0.5, batch 4096,
3 epochs. Epoch `e` shuffles with PCG64(`8281601 + e`) and drops the tail.
The public head steps first, then the privileged head, on the same batch.
There is no early stop and no train or test Brier. The test rows prove the
holdout exists. They are not a loss and they are not a decision input beyond
that count and the split audit.

## Teams

`battles_per_worker` is 1. A worker's PRNG is process-global, so two slots in
one process would interleave team draws and the sets would not be a function
of `(worker seed, k)`. Separate workers are independent. The worker seed is
`seed * 1000 + worker`, matching fastenv. The helper replays the host PRNG:
`[seed & 0xffff, seed >>> 16, 0x5eed, 0xfa57]`, three 4-word draws per battle
(team 0, team 1, battle seed), and emits `teamIds` for battle index `k`.
Seeds past 2^32 use the same ToUint32 conversion as the host. The helper
keeps one PRNG per worker seed and advances one battle at a time. A request
behind that cursor draws from the start again, so it cannot drift from a
full replay.

Before any fit step, two real games are dumped and their finished-game sets
are passed through the same `teamIds`. They must equal the helper's teams for
that worker seed at `k = 0` and `k = 1`. A mismatch raises, the official run
writes FAILED, and no head is trained. `host.js` is not edited.

## The frozen sample

Self-play, both seats, gen9randombattle, encoder v2, temperature 1, shaping
`(0, 0, 0)`, max 1000 turns. `own_tera` is the checkpoint flag. It is not
also passed through `v21_view`. Actions are CPU multinomial, generator seeded
with the run seed. An illegal sample is replaced with the smallest legal
index and the whole game is dropped, both seats. A non-finite feature or an
id outside its embedding drops the game the same way. A dead worker fails the
run. It is not restarted onto a new seed.

Game id is `{worker seed}:0:{k}`. The test split is `crc32(id) % 5 == 0`.
Collection stops when the train file has at least 2,000,000 rows, at least
2,000 train battles, and at least 2,000 test battles. The seed is 8281601,
with 4 workers. More than 6,000,000 rows before those minimums is FAILED.
An error share above 1 percent, or an empty-game share above 5 percent, is
FAILED. Games still open at the stop are not in the fit.

## Advantages and the score gradient

The fit does not make the advantages. On eight fresh rollouts, seeds
`8281701` through `8281708`, the same 4 workers and 1 battle each, rewards
are placed by `SeatLedger`: a row's reward is added to the previous open
decision, a new decision starts at 0, and a terminal row closes the seat.
With shaping zero, that reward is the terminal +1 or -1. This is the
collector's placement.

The bootstrap value is `tanh(logit / 2)`, the trainer's `value`, not the
logit. GAE uses gamma 0.9999 and lambda 0.754. The last row of a segment is
terminal, so its bootstrap is zero. Unfinished seats are dropped.

Privileged advantages are then rescaled causally inside the segment:
step `t` uses advantages `0..t` only,
`rms_pub(t) / max(rms_priv(t), 1e-8)`. Public advantages are not rescaled.

Each rollout keeps whole finished segments until it has at least 40,960
decisions, computes GAE on those whole segments, and the gradient sees the
first 40,960 rows of that close-order concatenation. If the cut falls inside
a segment, the kept rows still carry the whole-segment bootstrap. A prefix
that is not covered by a finished segment fails the run.

The score gradient is `ppo_losses()["pg"]` only. The behaviour log-probability
is the detached log-probability of this forward, so the ratio is 1 and the
clip range 0.1 does not bind. Advantage clip is 0. The network is in eval
mode and no `drop_seed` is passed, so id dropout is off. The weights are
differentiated and never stepped. A full rollout is micro-batched at 2048
and each piece is weighted by its share of the rollout, which is the mean
gradient. Minibatches are 4096, 3 epochs, tail dropped. Both arms share the
permutation from PCG64(`(8281701 + r) + 10007 * epoch`).

The full-rollout reference is standardised over its 40,960 rows. Each
minibatch is standardised over itself, which is what the trainer does to the
batch it differentiates. That second standardisation removes a global scale.
The running-RMS match still changes the shape inside a trajectory. The dummy
return read by the value term is not differentiated. The checkpoint value
head therefore contributes zeros to both parameter vectors.

Both arms see the same observations and the same actions. The rewards are
the trajectory's rewards. The advantages differ because the critics differ.

## The two statistics

One projector is used for every gradient: the K2 subsampled randomized
Hadamard transform, dimension 4096, seed 8281601, coded in `k4_decide.py`.
The 20 percent bar is not inflated. Both arms share the projection, and the
gate is a paired relative reduction.

The reference for rollout `i` is the mean of the other rollouts' full
projected score gradients for that same arm. A rollout is not its own
reference. Relative MSE is the median over that rollout's minibatches of
`||g - ref||^2 / ||ref||^2`. The rollout's reduction is
`(median_public - median_private) / median_public`. If any public median is
at most 1e-12, the run is FAILED. The reported reduction is the mean of the
eight rollout reductions.

Coherence is the dg-06 ratio. `|E g|^2` is the cross-rollout estimator on the
projected minibatch gradients: pairs from the same rollout are excluded.
`E|g|^2` is the mean squared norm of those minibatches. The ratio can be
negative. It is not a cosine, and it is not K2's half-cosine.

The bootstrap draws 10,000 resamples of the eight rollouts, percentile
Hyndman-Fan type 7. A drawn rollout brings its minibatches along for the
coherence resample. The MSE resample draws the eight reductions. Seeds are
8281602 for the MSE bound and 8281604 for the coherence bound. Eight rollouts
is the sample. It is not increased after the interval is seen.

## Leakage

Advantages enter the score loss as numpy constants. After that backward,
every privileged parameter has gradient `None` or all zeros. The official
run checks this on each rollout. The unit test uses a tiny torch module, with
no environment: a detached advantage leaves the privileged gradient empty and
the actor gradient nonzero, and an undetached advantage is detected. The
actor gradient is expected to change when the set changes the advantage
values. The test is that the privileged module is not in the graph.

## Stage 1, locked now and not written

Stage 1 code does not exist. It is written only after a Stage 0 GO, with its
own pre-registration before any fork step. The fork is the portfolio's: a
matched 200M run, 8,000 duplicate pairs, GO only if the head-to-head delta
is at least +1.5 and the lower 95 percent bound is above 0.

Two stability kills are fixed now so they are not chosen after the fork.
The running-RMS match fails the fork if the mean of the privileged advantage
RMS over the public advantage RMS differs from 1 by more than 0.05. The fork
also fails if the privileged arm's mean clip fraction exceeds the public
arm's by more than 0.05, or its mean 95th percentile of the PPO ratio exceeds
the public arm's by more than 5 percent relative. There is no 100M interim
screen. A Stage 1 GO still does not edit the player.

## What this run does not change

`lookahead2.py`, `src/porygon/v2/model.py`, the production player, and
`fastenv/js/host.js` stay as they are. A KILL or a FAILED does not start
Stage 1. Smoke is not an input and must not write `VERDICT.txt`. The run is
an overlap step on the data-host allocation, currently an NVIDIA A16. The
step refuses a GPU whose name is an A30 or an A40. The GPU Dojo VM is not
used for this measurement.

The closing line of a GO is "Stage 1 is authorised by this result."
Every other decision ends with "This result does not authorise Stage 1."
