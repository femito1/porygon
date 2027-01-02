# HALFRATE: does the grown network still learn something if its steps are half as large?

Registered 2027-01-02, before any step of this training and before any game of its match. The design is Codex astra's ninth answer (`docs/council/astra-20261227/DECISION-11.md`, section 2). This file writes it down as it will be run.

## The question

The main training has shown no gain in raw strength over its last 647M decisions (`../netv2_trend/RESULT.md`: -0.50 [-1.54, +0.54] points). It uses the same learning rate, 7e-5, as on its first day. Astra's hypothesis: a step of this size is now large enough to wipe out some of the small improvements that a grown network still finds. A training with smaller steps would then keep them.

An older run (G9r, `docs/thesis/results.md`) let the learning rate fall during the first 50M decisions of a new network. It says nothing about a network after several billion.

## What was known when this was written

The result of TREND, and NOAUX's (`../netv2_noaux/RESULT.md`), which used the same control: without the side tasks -1.61 [-2.06, -1.17]. No number about a grown network with a smaller learning rate exists, apart from the cooldowns, which every network here gets.

## The two trainings

| | control (finished 2026-12-29) | halfrate (new) |
|---|---|---|
| start network | `sight-300.pt`, sha a99f350ed3659e31, 5,685,054,256 steps | the same file |
| learning rate | 7e-5 | **3.5e-5** |
| first stage, seed 9123101 | to +32M steps | the same |
| second stage, seed 9123102 | to +64M steps | the same |
| cooldown, seed 9123103 | 5M more steps, half a cosine from 7e-5 down to 7e-6 | the same form, from 3.5e-5 down to the same 7e-6 |
| side tasks | weight 0.1 | the same |
| old opponents | 2,013 files, list 1b6c08f3e0a1a219, and its own newer versions | the same files, and its own newer versions |
| program | TERAMATCH's pinned tree | the same files; only this folder's scripts are added |
| machine | A40, alone on the card, 10 cores | the same kind |

The trainer's command line is the control's, but for `--lr 3.5e-05` and, in the cooldown, `--final-lr-frac 0.2` (a fraction of the start rate: 0.2 of 3.5e-5 is 0.1 of 7e-5). `tests/test_halfrate.py` compares the two. The network's weights are also pulled towards zero in proportion to the learning rate (AdamW), so this pull is halved with it; that belongs to the change. The running average of the weights, which plays the match, has the same length in both.

The same seeds fix the starting conditions, no more: the games run in eight processes, and the networks differ after the first step. One run on each side cannot tell a small effect from the luck of a training run. That is why an advance needs a point, and why it then has to be confirmed.

## Checks

1. `install.sh` checks the control's cooled network (80375f5537c0fe1b) and start network, and that every file of the control is what it was for NOAUX (`CONTROL.sha256`). These files are only read and must stay.
2. `rehearse.sh`, on an A40: the whole driver with very short stages, its own seeds, the trainer killed once.
3. At the end: every update of both trainings must have the learning rate of the table, by its log (three digits), and the optimizer must have been left with the rate of the last update. Otherwise there is no result. (`budget.py`; its formula is compared with the trainer's own schedule in the tests.)

## Time

As for NOAUX: counted from the trainer's own speeds, without pauses. If the two trainings differ by at most 5%, there is a verdict. If they differ by more, the match is still played and reported as a comparison at the same number of decisions, **without a verdict**. The steps of the two must agree within 200,000.

## The match and the rule

The two cooled networks play each other directly: raw, temperature 0.5, 20,000 pairs of games with the same teams both ways round, 50 shards of 400 pairs, seed 9150201 (never used). A shard counts only if it proves what it is. More than 1% void games: once more with seed 9150202. D = halfrate's mean score in percentage points above 50, with a 95% interval over pairs. Scored once, after all shards are there.

- **ADVANCE**: D is at least +1 and the lower end of the interval is above 0.
- **CLOSED**: the upper end is below +1.
- **UNDECIDED**: anything else.

CLOSED and UNDECIDED both mean: the network is archived, the run is not extended, and no other learning rate is tried.

ADVANCE changes nothing online and nothing in the main training by itself. It earns a match with search against both the trained control and the live network, with a registration of its own.

Astra's expectation: between 0 and +1.

## When and where

On the A40, alone on the card, after DEDUCE's match, which has the card before it: about 15.3 hours of training and half an hour of match. Everything is kept in `~/porygon-runs/halfrate`, about 0.9 GB at most (two checkpoints of the running stage instead of three, and none of a finished stage but its last network). The rehearsal's files lie in the machine's memory. Room is made before by moving NOAUX's checkpoints and its rehearsal to the laptop, every file compared by its checksum.
