# NOAUX: does the network play better if it is not also trained to guess the opponent's hidden information?

Registered 2026-12-30, before any step of this training and before any game of its match. The design is Codex astra's seventh decision (`docs/council/astra-20261227/DECISION-7.md`, sections 1 to 3, 14:50:01Z). This file writes it down as it will be run.

## What was known when this was written

- The decision was made before anybody had read TERAMATCH's result. It says that the control is reused whatever that result is.
- TERAMATCH finished at 14:45Z. I (Claude) saw its result at about 14:50:19Z, before writing this file: UNDECIDED, tera minus control +0.79 [+0.35, +1.24]. So the control reused here is known to be weaker than the network with Tera inputs by that much in direct games. Nothing in the design was changed because of it.
- No number about a training without the side tasks exists.

## The question

The network learns six more things beside playing: the opponent's items, abilities, Tera types and moves, the Pokemon not yet seen, and the opponent's next action. All of them push on the shared part of the network, under one common limit for the size of a step, and that limit was reached in every minibatch that was looked at. The live search does not use these six outputs. They are worth having only if learning them makes the shared part play better. If they do not, they cost strength.

## The two trainings

| | control (finished 2026-12-29) | noaux (new) |
|---|---|---|
| start network | `sight-300.pt`, sha a99f350ed3659e31, 5,685,054,256 steps | the same file |
| weight of the side tasks | 0.1 | **0** |
| first stage, seed 9123101 | to +32M steps | the same |
| second stage, seed 9123102 | to +64M steps | the same |
| cooldown, seed 9123103 | 5M more steps, learning rate down to a tenth | the same |
| old opponents | 2,013 files, list 1b6c08f3e0a1a219, and its own newer versions | the same files, and its own newer versions |
| program | TERAMATCH's pinned tree | the same files; only this folder's scripts are added |
| machine | A40, alone on the card, 10 cores | the same kind |

The trainer's command line is the control's, but for `--aux-coef 0` (`tests/test_noaux.py` compares the two). The faster opponent code and the new protection against extreme numbers are not used, because the control did not have them. The six outputs are still computed and their losses logged, so the work per step stays the same. A restart after a crash uses the seed plus 100, as in TERAMATCH; the control needed none.

The same seeds do not make the two runs equal move by move: the games run in eight processes, and the networks differ after the first step. They fix the starting conditions, no more. One run on each side can not tell a small effect from the luck of a training run.

## Checks before the training may start

1. `install.sh` copies the pinned tree, checks the control's cooled network (80375f5537c0fe1b) and start network, and writes down the checksums of everything the control left (`CONTROL.sha256`). These files are only read and must stay.
2. `rehearse.sh`, on the A40: the whole driver with very short stages, its own seeds, the trainer killed once. In each stage, on the first real minibatch and with the trainer's own losses (`auxcheck.py`): the gradient with the side tasks at weight 0 is the gradient of the loss without them; at weight 0.1 it differs; and in the 22 parameters that only the side tasks reach, the gradient that the trainer itself has gathered is exactly 0. It also prints how large the side tasks' share is, for the record.
3. At the end of the real training: in those 22 parameters the optimizer's running mean of the gradient must be 0 at the end of every stage, while the control's is not. Otherwise there is no result. Exactly (Astra's correction, 2026-12-30 15:35Z, before the rehearsal): `budget.py` asks that the largest of them is below one millionth of the control's smallest stage value, and that the control's are above 1e-9; the mean only decays towards 0, so an exact 0 is not demanded.

## Time

Counted as in TERAMATCH, from the trainer's own speeds, without pauses. If the two trainings differ by at most 5%, there is a verdict. If they differ by more, the match is still played and reported as a comparison at the same number of decisions, **without a verdict**. The steps of the two must agree within 200,000.

## The match and the rule

The two cooled networks play each other directly: raw, temperature 0.5, 20,000 pairs of games with the same teams both ways round, 50 shards of 400 pairs, seed 9130201 (never used). A shard counts only if it proves what it is. More than 1% void games: once more with seed 9130202. D = noaux's mean score in percentage points above 50, with a 95% interval over pairs. Scored once, after all shards are there.

- **ADVANCE**: D is at least +1 and the lower end of the interval is above 0.
- **CLOSED**: the upper end is below +1. The side tasks stay.
- **UNDECIDED**: anything else. The network is archived; the run is not extended.

ADVANCE changes nothing online by itself. It earns 6,000 new pairs with search for each side against P3 and against G9P4, counted equally, compared both with the trained control and with the live network, under MAIN7085's rule (`scripts/netv2_main7085/PREREG.md`). Then the usual harm check against Foul Play, then a randomized trial in the arena. Those games get their own registration.

Astra's expectation: between −1 and +1.

## When and where

In the next stretch of the A40 that belongs to training, after the current decisions about the network's form (MAIN7085, TERAMATCH, SIZE) and the queue behind them (SIXTURNS, MOVES, the one-hour speed check): in a job of its own on the A40, 1606088 (`job.sbatch`), which starts when job 1604277 ends. (Written first: at the start of job 1604635 through `runs/g9/INLINE_CMD`. The shared disk takes no new file since, so that way is closed; the program is the same.) About 15 to 16 hours of training and one hour of match. Everything is kept in `~/porygon-runs/noaux` (about 1.6 GB).

## Before the start: the rehearsal (2026-12-30 15:53Z, on the A40)

Passed, with every check of the list above. The size of the side tasks' push, on the first real minibatch (2,048 decisions) of each start, for the record; no decision hangs on it:

| | rest of the loss | side tasks at weight 0.1, in the shared network | cosine between them |
|---|---|---|---|
| first | 1.740 | 0.071 | +0.025 |
| second | 1.794 | 0.086 | +0.010 |
| second, after the restart | 1.689 | 0.076 | +0.148 |
| cooldown | 1.788 | 0.073 | -0.074 |

So they make up about 4 to 5% of one minibatch's gradient. Most of such a gradient is noise, so this is the size of the push, not of its lasting effect. The match between throwaway networks of the rehearsal is not a result.
