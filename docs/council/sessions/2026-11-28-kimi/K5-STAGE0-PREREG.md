# K5 Stage 0 pre-registration

Ordered public-history tokens against an observation-only probe and a
shuffled-history probe, on frozen cd@2030. This file is written before any
next-action cross-entropy, return Brier, or ECE is computed. The pins below
are the code that is allowed to compute them.

Actor checkpoint: `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`,
md5 `55940b3f79245514c8444bf57972487c`.

Opponent nets, pinned before the run:
`runs/g9q-cd1350/final/01355036714.pt` md5 `6cf40c0cd5526b5f4f5b903ec883d66d`,
`runs/pretrain/P4-g9-s2.pt` md5 `693c881e8be07ae6bfe09f5ecdf08145`,
`runs/pretrain/P3-g9-s2.pt` md5 `3e600174ddb006b2b7eb8a2db0691650`.

Pins: `k5_decide.py` `3282c900a89505d6c2cbaa57c503bb6e`,
`k5_events.py` `98d9038d3e145bd65a053ed3b4590653`,
`k5_heads.py` `2e30c335b273957d2b464e0cb714fc36`,
`k5_run.py` `dcd4141d8d022a36e59cd836d318a932`,
`runtime/host.js` `6a6958fc9045aa90adf5556b22ab9300`.

## The question

The portfolio's gate is the only one. Fit three probes on the same
transitions. On opponents that were never in the fit, the ordered-history
probe must beat both the observation-only probe and the shuffled-history
probe. GO only if all of the following hold. Otherwise KILL.

- Next-action cross-entropy falls by at least 1.5 percent against each
  control, and the game-bootstrap 95 percent lower bound on the absolute
  difference (control minus ordered) is strictly greater than zero.
- Terminal-return Brier falls by at least 1 percent against each control,
  and the same lower bound on that absolute difference is strictly greater
  than zero.
- The 10-bin ECE of the terminal-return probability does not rise by more
  than 0.005 against either control.

Slack 1e-12 applies to the point relative and ECE gates, not the bootstrap
lower bounds. A count, a zero gate that is not closed,
a control score at or below 1e-12, or a sample that cannot support the
comparison is FAILED. FAILED is not a scientific KILL and does not authorise
Stage 1 either.

The revised note also said to kill an ordered-versus-shuffled gain below
0.5 percent, and to hold out teams and species. Those are not separate
portfolio gates. The 1.5 percent and 1 percent bars already require the
shuffled comparison. Team and species holdouts are not computed, and they
cannot be added after a number exists. Next-action ECE is not computed.
Losses on the training opponents are not a decision input.

## Events

The last eight public events before a decision, left-padded. A token has
turn, relative turn offset, side (1 us, 2 opponent), species, first-seen
slot, event type, move or switch identity, target, damage-fraction bin,
faint, revealed item, revealed ability, revealed tera, and the position of
the token in the presented window. Event types are move, switch (including
drag and replace), damage, faint, item, ability, and tera. Anything else in the log is
not a token. Several events in one turn keep their log order.

Damage bin is `ceil(lost * 8)` in 1..8, or 0 when the public HP fraction did
not fall. The fraction starts at 1 the first time a position is seen. A public heal or sethp updates every pokemon-HP pair on the line and is not a
token. The next damage bin uses the updated fraction.
Switch identity is the species id plus the move-vocab size, so it does not
share an embedding row with a move id.

No unrevealed attribute is encoded. `|request|` JSON is read only to decide
whether the side must act (`active` or `forceSwitch`, and not `wait` or
`teamPreview`). The team inside that JSON is never copied into a token. A team-preview request does not set decisionPending, so the host emits no row for it and this parser emits no window for it.
The overlay host writes side 0's client log and does not write the true
team, the input log, or the full simulator state. The shared fastenv tree
is not modified.

The shuffled window keeps the same non-pad rows and destroys their order.
Its index is the new position, not the old time. The observation-only probe
sees an all-zero window. The shuffle stream is PCG64(`8281811 + battle * 10007 + decision`).

## Probes

None of the three is the checkpoint policy or the checkpoint value head.
The trunk stays at cd@2030, in eval mode, and its context is detached.
The context is the field token concatenated with the live own-active token
and the live opponent-active token, 768 floats.

Each probe is the same module. Event fields are embedded, a token MLP runs,
and the eight tokens are averaged. A projection from that average into the
observation stream uses PyTorch default initialisation. A scalar gate in front
of it is zero, so tanh(gate) is zero at initialisation and the history branch
does not move the logits. The embeddings and the token MLP are not zeroed.
During training the gate and the projection can learn; the initial gate check
still requires zero and nonzero windows to match before the first step. The observation MLP, the action head, and
the value head use PyTorch defaults. Construction order under
`torch.manual_seed(8281801)` is observation-only, then ordered, then shuffled.
AdamW is built after the modules are on the device. Weight decay is 0.01 on
every rank-2 parameter and 0 on the rest.

The action target is the opponent's action index in its own frame, from
`opp_prev`, in `0..25`. A missing or out-of-range action is not in the
cross-entropy. The mean is over the remaining labelled rows; one unlabelled row does not reject the rest. A bot has no side-1 row, so its choice is labelled with the action index actionToChoice returns for that choice and written into the next side-0 row's opp_prev. The overlay emits a pending side-0 row before the bot writes opp_prev for the
following row, records only the first bot answer until that row copies it, and
does not replace that staged action with a later bot-only request such as the
switch after a faint. It does not store the bot choice on slot.choice, and it
ignores any phantom side-1 STEP while dynBot is active, including before that
packet is recorded on slot.choice. The value target is the seat's terminal `(win + 1) / 2` on
every kept decision. Loss is that cross-entropy plus binary cross-entropy
with logits. AdamW learning rate 7e-5, betas (0.9, 0.999), epsilon 1e-8,
gradient clip 0.5, batch 4096, 3 epochs. Epoch `e` shuffles with
PCG64(`8281801 + e`) and drops the tail. The same permutation is used for
all three probes. The observation-only probe steps first, then ordered,
then shuffled. There is no early stop. The training loss is not a decision
input.

Before the first step, each probe must match a zero window and a nonzero
window to 1e-6. If it does not, the run is FAILED.

## Sample

Side 0 is always cd@2030. Side 1 rotates, in this order, one opponent per
battle: cd@1350, P4, the heuristic bot, BC-P3, max power. BC-P3 and max
power are the holdout. A battle is entirely train or entirely test. Only
side 0 is scored. `battles_per_worker` is 1. The worker seed is
`8281801 * 1000 + worker`. Actions are temperature-1 samples from the legal mask, using a CPU
generator seeded with 8281801. Nonfinite logits are replaced with 0
before the mask. A row whose legal logits are all nonfinite therefore
draws uniformly over the legal actions. The battle is kept. After 20,000
decision rows, if more than 1 percent of those rows had a nonfinite legal
logit, the run is FAILED. An empty mask, or a draw outside that mask, is
replaced with the smallest legal index and the whole battle is dropped. Rows of one batch are applied in order: a terminal row closes its battle before any later row of that batch is stored, so the next battle's opening decisions stay on the next battle.
A dropped battle is an error, including a terminal simulator rejection with
no stored decision rows. A later decision can carry the host retry flag
because Showdown rejected the previous choice and asked again. That flag
does not drop the battle. An ended battle with no decisions is empty.
Error share above 1 percent, or empty share above 5 percent, is FAILED.

Stop when the training rows reach 1,000,000, the training and test battles
together reach 20,000, the test battles reach 2,000, and the test rows
reach 50,000. More than 3,000,000 stored rows, or more than 80,000 games,
before that point is FAILED. A worker that dies is FAILED and is not
restarted onto a new seed.

## Decision

Cross-entropy is the mean next-action NLL on test rows that have a label.
Brier is the mean squared error of the sigmoid value against the terminal
label, on every test row. ECE uses 10 equal-width bins of that probability.
The relative drop is `(control - ordered) / control`.

The bootstrap resamples test battles, 10,000 times, type-7 percentiles.
The four streams are PCG64(8281802) for the cross-entropy difference against
the observation-only probe, 8281803 for its Brier difference, 8281804 for
the cross-entropy difference against the shuffled probe, and 8281805 for
its Brier difference. The number of battles is not increased after the
interval is seen.

## Stage 1

Stage 1 is not written and is not run unless this decision is GO. If it is
GO, the locked rules are: one routed history arm and one same-checkpoint
control, 100M steps each, then the same 5M cooldown, with no other recipe
change. Frozen opponents that are not given history must keep their
observations and logits within 1e-6 of the unrouted net. The comparison is
4,000 duplicate pairs. GO only if the history arm's win rate is at least
52 percent and the paired lower 95 percent bound is above 50 percent, and
the mean against cd@1350, P4, and the heuristic does not fall by more than
1 point. A later 200M extension is a scale-up after that GO, not this fork.
A Stage 1 GO still does not edit the production player.
