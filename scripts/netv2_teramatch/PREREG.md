# TERAMATCH: does a network play better when it is told what Terastallizing changes?

Registered on 2026-12-28, before any training step and any game. The design is Codex's (`docs/council/astra-20261227/TERA-MATCHUPS-SPEC.md`, sections 5 and 6; its review: `TERA-MATCHUPS-REVIEW.md`). This file says how it is carried out.

**Question.** The network gets 16 more numbers per action (`porygon/v2/damage.py`, `tera_matchups`): what the opponent's moves threaten now and after our own Tera, and what each of our moves does now and against the Tera types that the opponent may still have. Everything they are made of is known to the network already. Do 64 million more training steps with them give a stronger network than the same time without them?

**Two arms, one difference.** Both start from the same uncooled network `sight-300.pt` (a99f350ed3659e31, 5,685,054,256 steps), with its counters, moving average and optimizer state.
- *control*: goes on as it is.
- *tera*: the same network with the new inputs added (`upgrade.py`, seed 9123100): 8,992 new parameters that end in zeros, so it plays the same at the start to the last bit. The optimizer's state is moved by parameter name; only the new parameters start without one.

Everything else is the same: the flags of `netv2_sight/run_sight.sh` (rollout 40,960, batch 4,096, micro-batch 2,048, 3 epochs, learning rate 7e-05, full precision, 8 workers of 48 games, half of them self-play; of the others 67% against fixed networks, 8% against simple bots, 25% against old versions), no new warm-up, no optimizer reset. The old opponents are the 1,999 files and 14 fixed networks of SIGHT's pool (list: `POOL`); each arm then adds its own versions, one every 2.5M steps, and never sees the other's.

**Stages, one after the other on one A40** (`train.sh`), control first:

| Stage | control | tera | Seed (both arms) |
|---|---|---|---|
| first | to +32M steps | to +32M steps | 9123101 |
| second | to +64M | until its first and second stage took as long as control's | 9123102 |
| cd | 5M, learning rate down a cosine to 7e-06 | as long as control's | 9123103 |

A stage that has to be started again goes on from its newest regular checkpoint (every 5M steps) that the log covers, with seed +100. A run whose guard has tripped is never continued. If the job moves, only another A40 will do; machine, cores, speed and stage borders are noted.

**Equal time** (`budget.py`, from the logs' speeds only): time = steps / speed with the median speed of every 50 updates, so a pause does not count. tera's step number for the second stage and for the cooldown are each worked out once, from the median speed of its last 200 updates of main training. Before that, each stage must be whole: its log begins at its start network, misses no update and ends at its final network. If the whole training times differ by more than 5% at the end, there is no verdict.

**The match** (`eval.sh`, `score.py`): the two cooled networks play each other directly, without search, temperature 0.5, November sets, 20,000 pairs of games (the same teams both ways round), seed 9130101, 50 shards of 400 pairs; tera is side A in the shards with an even number and side B in the others. D is tera's mean pair score in percentage points above 50, with a 95% interval from the pairs (about ±0.45). Scored once, when all pairs are there. Every shard has to prove what it is (networks, side, seed, pairs, both games, scores counted again from the winners); one that can not is played again. If the training times are not equal, nothing is played. More than 1% void games: the match is void and is played once more with seed 9130102; void again: no verdict.

| Result | Decision |
|---|---|
| D at least +1 and the lower end above 0 | ADVANCE: a match with search at equal thinking time against P3 and G9P4, equally weighted, registered on its own before it is played |
| upper end below +1 | CLOSED: both kinds of inputs are dropped |
| anything else | UNDECIDED: kept on file, the training is not made longer |

Only a pass with search earns the check for harm against Foul Play, and after that a trial in the arena. The main training line does not wait for any of this.

**Before the start** (each must pass): the inputs agree with Showdown's simulator (`simcheck.py`); the added network is the same to the last bit and all ways to compute it agree (`audit.py`; on a graphics card the damage numbers within 1e-5 and the logits within 5e-5, with the compiled layers in use, `gpucheck.py`); every opponent file opens and builds; a short rehearsal of the whole script with real training for both arms and a trainer killed in the middle (`rehearse.sh`, seeds of its own). Only the rehearsal writes `READY`, with the checksums of the code, the list of opponents and the start network, and without it `train.sh` does not start. The rehearsal's networks are thrown away, and the few games between them mean nothing.

**While it runs** only speed, memory, losses and the trainer's own guards are looked at. The opponents must be the right ones: before every start all files are counted and opened; after every stage the shares of self-play, fixed networks, old versions and bots among the games must be SIGHT's (49 / 34 / 13 / 4%, within 2 points on average, no update far off), and at most 100 opponents in an arm may have failed to load (such a one plays at random). Anything else stops the comparison without a verdict.

**What to expect.** Codex: 0 to 1 point raw, low confidence. The network already sees much of what goes into the new numbers.

**What this can not show.** One training run of each kind: the interval covers the games, not the luck of training (two forks of the same network differed by about 0.5 raw). A small gain below one point is not looked for here.

**Checked by Codex (@Enji) before the start** (2026-12-28, 01:33Z): design and scoring as specified; seven weaknesses in the scripts, all corrected before any training: a pool that can not be listed at the start was silently replaced by bots; a log without its beginning could certify unequal times; a tripped guard could be forgotten when the job was cut off; the rehearsal could report success after a failure and used the match's seeds; a full disk could prevent the start of the next job; swapped match files would have turned the result round; an unequal training would still have been played. `tests/test_teramatch_driver.py` has a case for each. A second check (01:47Z) allowed the start once a fresh rehearsal has written `READY`; its four smaller points are corrected too (settings left in the environment, void games of zero turns, a first listing that half succeeds, an old acceptance file).

**Changed before any training (2026-12-28, 03:05Z), decided by Codex (`TERA-MATCHUPS-GATE.md`).** The first check on the graphics card failed: up to 2.0e-2 between the compiled and the plain way for the logits, 1e-5 was allowed. The cause is an error in the old damage code, not in the new inputs: Low Kick, Grass Knot, Heavy Slam and Heat Crash go by weight in steps, 10 of the 509 species weigh exactly a limit, and a weight comes back from its logarithm with an error in the last digit. The plain way had 6 species and 692 pairs of species in the wrong step, the compiled way others. With a relative margin of 1e-5 all are right (`weights.py`, counted in whole hectograms against Showdown's rules), on both ways.
- The correction holds for both arms, all their opponents, the moving averages and the match. The one difference between the arms stays the new inputs. Both arms start from a network that was trained with the error.
- The limit for the logits is now 5e-5, because ordinary differences in the last digit reach 2.1e-5 (99% are below 1.1e-5); the damage numbers themselves must agree within 1e-5, all weight steps must be right, and the check is made on two sets of 4,000 decisions (seeds 9123191 and 9123192). If either fails, the limit is not raised again.
