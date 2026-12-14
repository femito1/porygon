# K6 Stage 0 pre-registration

Detached recurrent belief against a width-matched nonrecurrent probe and a
legal history shuffle, scored on unrevealed item, ability, and move
log-loss. This file is written before any of those losses are computed.
No fit and no cluster submit until K5 Stage 0 has a recorded decision and
a fresh review of the pinned harness returns VERDICT: PERFECT.

The portfolio is the gate. C4 revised supplies the sample size and the
numeric cuts the portfolio left blank. It does not add comparators.

Code pins, written before any fit: `k6_decide.py`
`9dba4f69609e56e1d269bde68df14a6c`, `k6_belief.py`
`675175480797fcff4cfb94a0112c8b8a`, `k6_seq.py`
`59b59ce8c078c53a5b2bd2c65219cf72`, `k6_fit.py`
`44f6f3a58e1236db94bd7aef51a6eeef`, `k6_labels.py`
`d72fe8db587beec37a0f91493e5626fb`, `k6_public.py`
`487bc059eb343687e2291c85796e26a1`, `k6_rows.py`
`0afd6d6f773ad878ce8017e3f0fe836f`, `k6_fold.py`
`11c2bd2f40351a1d215dae63508d4aec`, `k6_hist.py`
`0f9701bc49608a5d8249d47d95325cfb`, `k6_run.py`
`722764907e99637ff17158e6989ddb4b`. A change to a pinned file
invalidates the review. The runner refuses to start until K5 Stage 0
has a recorded decision.

Actor checkpoint, same frozen net as K5:
`/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`,
md5 `55940b3f79245514c8444bf57972487c`.

## The question

On opponents that were never in the fit, does a detached recurrent
posterior over the opponent's hidden item, ability, and moves beat both
a width-matched nonrecurrent update and the same recurrent update run on
a shuffled public history?

GO only if every line below holds. Otherwise KILL.

- Macro log-loss on still-unrevealed attributes falls by at least 5
  percent versus the nonrecurrent probe, and the game-bootstrap 95
  percent lower bound on (nonrecurrent minus recurrent) is strictly
  greater than zero.
- The same 5 percent cut and the same strict lower bound hold versus
  the legal history-shuffle probe.
- Ten-bin ECE of each attribute does not rise by more than 0.005 versus
  the nonrecurrent probe. The bin is the probability of the predicted
  class, and the outcome is whether that class was the true label.

Slack 1e-12 applies to the point relative cuts and to the ECE cap. It
does not apply to a bootstrap lower bound. A control score at or below
1e-12, a sample that misses the counts below, or an error share above 1
percent or an empty share above 5 percent is a harness failure, not a
scientific KILL and not a GO.

## What is not a gate

These are not decision inputs. C4 named some of them. The portfolio did
not fund them as kill lines.

- A static, untrained marginal.
- Opponent next-action cross-entropy.
- Residual return Brier.
- Species holdout.
- Pre-Tera supervision, removed-item state, `aux_tera`, and `damage.py`.
- Whether K5's history tokens helped. If K5 is GO, both K6 probes
  receive the same ordered public-history tokens. If K5 is KILL, neither
  probe receives them. Recurrence is the only difference either way.

## Sample

20,000 complete on-policy battles, of which at least 2,000 are test
battles. The runner stops without writing a verdict if games exceed
80,000 before that sample is full, or if the error share is already
above 1 percent after 1,500 games. Smoke fits the probes and does not
write VERDICT.txt. The official sample uses 4 workers and 1 battle per
worker, with a 1000-turn cap.
The opponent cycle matches K5: cd@1350, P4, heuristic, BC-P3, max_power.
The whole battle is train or test. Test opponents are BC-P3 and
max_power only. No species holdout. Only side 0 is scored. A battle that
ends with no scored decision is empty. A crashed battle, an illegal
sampled action, or a terminal rejection is an error and is not stored.
A later decision can carry the host retry flag because Showdown rejected
the previous choice and asked again. That flag does not drop the battle.
A terminal rejection still drops it.
Actions are temperature-1 samples from the legal mask. Nonfinite logits
are replaced with 0 before that mask. A row whose legal logits are all
nonfinite therefore draws uniformly over the legal actions, and the
battle is kept. After 20,000 decision rows, if more than 1 percent of
those rows had a nonfinite legal logit, the run stops without a verdict.
An empty mask, or a draw outside the mask, drops the battle. The error
share and the nonfinite share are both checked on the current step before
a full sample is accepted, and again before any fit.

## Labels and inputs

The simulator's true item, ability, and moves are labels. They are not
inputs. An attribute is unrevealed at a decision when the public stream
up to that decision has not revealed it. Revealed attributes are left
out of the loss. The item loss is the mean over still-unrevealed items,
the ability loss over still-unrevealed abilities, and the move loss over
still-unrevealed moves. The macro loss is the unweighted mean of those
three means. If any of the three means has no labels, the run is a
harness failure. A missing type is not dropped and not filled with zero.

A seen opponent slot uses the public flags: item_known, ability_known,
and move slots whose public probability is 1. A flag of known drops that
attribute. An unseen slot has no public token; its item, ability, and
non-empty moves are all unrevealed. A true move id of 0 is an empty slot
and is not a label. Item id 0 and ability id 0 are the none class and
are labels while that attribute is unrevealed. Truth comes from opp_team in the existing fastenv
row. It is not an input to the probe.

The recurrent probe carries one detached posterior embedding per
opposing slot into the next decision and updates it from that embedding
plus the public observations that are legal at the current decision.
There is no backpropagation through time. The nonrecurrent probe is the
same width and the same readout, and it sees only the current public
features. The shuffle probe is the recurrent probe on a pinned
permutation of that battle's own public events: same events, no private
fields, no events from another battle. The permutation may break causal
order. That is the leakage control.

## Fit

Seeds, locked now: init and fit 8281901. Bootstrap versus nonrecurrent
8281902. Bootstrap versus shuffle 8281903. One permutation per battle, stream
PCG64(8281911 + battle_id * 10007). Width 64. AdamW, lr 7e-5,
betas (0.9, 0.999), eps 1e-8, decay 0.01 on matrices only, clip 0.5,
3 epochs. Each optimizer step is one complete battle, in that
battle's decision order. That step's loss is the unweighted mean of the
item, ability, and move means. An attribute with no labels in the battle
is left out of the step and is not filled with zero. The three probes start from the same weights.
The nonrecurrent probe reads a zero state. The other two read their own
detached previous state. Those choices are locked before the fit.

## Public vector

Each opposing slot contributes 15 numbers. None of them is read from the
true team. Nine flags: present, active, fainted, revealed, hp fraction,
item_known, item_none, ability_known, n_moves_known. Then the public item
id when item_known is set, else 0. Then the public ability id when
ability_known is set, else 0. Then up to four move ids whose public
probability is 1, padded with 0. Unknown posterior candidates stay out.

If K5 Stage 0 is KILL, no probe receives a history window. If it is GO,
each probe embeds the same ordered 8 by 14 public-event window K5 uses,
mean-pools the eight tokens, and concatenates that 16-vector onto every
opponent slot. The window stays with the decision that produced it. The
shuffle reorders decisions, so the window moves with its decision and
not with the visit order. On a GO the collector reads side 0's public
stream and stores one window per decision. A count mismatch drops the
battle and counts as an error. A KILL stores no windows. The run uses the
K5 overlay host, which writes side 0's stream only. That host is
`6a6958fc9045aa90adf5556b22ab9300`, with `fastenv.py`
`eeed1d0328360f85c105a53de23d3b1e` and `dump.js`
`bc2e6a152d765e3d097b320b5f5a3a04`.

Bootstrap resamples test battles, 10,000 reps, type-7 percentile.

## Stage 1, not started

Stage 1 runs only after a recorded Stage 0 GO, its own pre-registration,
and its own PERFECT review. The numbers below are locked so they are not
chosen after seeing Stage 0. One routed 200M-step recurrence fork and a
matched control. At 100M, 4,000 duplicate pairs are a harm screen only:
KILL if the upper 95 percent CI is below 50 percent. At 200M, 8,000
duplicate pairs. GO only if the paired win-rate difference is at least
+1.5 points and the paired lower 95 percent CI is above zero, with no
more than a 1 point loss on the fixed historical/BC suite. Otherwise
KILL. A Stage 0 KILL does not start Stage 1 and does not edit the
production player.
