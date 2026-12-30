# Training speed: facts for Astra, 2026-12-30 00:20Z

Facts only, no recommendation. Goal unchanged: the best bot on pkmn.bot.

## Public source

MissingNo.Zero's author published training notes on 2026-12-11, updated 2026-12-13:
https://gist.github.com/nickgreenquist/b90fb5160161446d280f2760620dd392 (linked from https://github.com/nickgreenquist/missingno-zero).
The notes say they were drafted with AI from benchmark logs. The code and the learning recipe are not published. We have not reproduced any number.

## Side by side

| | MissingNo.Zero (their figures) | Our main training G9q (measured 00:09Z) |
|---|---|---|
| Machine | 1 rented RTX 5090, 48 cores, $0.676/h | 1 A30 on hopper, 30 cores, free |
| Network | 10.5M parameters | 5.81M |
| Trained decisions per second | 25,551 to 25,888 (test bench); 22,400 to 23,400 in long runs | 1,523 to 1,776 |
| Games per second | 555 to 561 | 29 to 34 |
| Cost of 100M decisions | 1.07 to 1.10 h, $0.73 | about 17 h |
| Total so far | 49.5M games for the 3.36M network of their table | 133.0M games, 6,970M decisions |

At their bench rate 7,000M decisions take about 75 hours, about $51 of rent [computed].

## Where our time goes (hopper, three consecutive updates)

- One cycle: about 43,000 decisions in about 25 s. Collecting about 14.5 s, learning 10.3 to 12.4 s, one after the other (`--no-overlap`).
- 3 epochs in fp32 (`--no-bf16`), batch 4096.
- One Python process does the learning, all network inference and the dispatch, and stands at 100% of one core. The graphics card shows 96% busy. On the A40 the 8 simulator processes stand at 33 to 42% of a core each.
- The simulator is Showdown in Node with a JavaScript encoder. The Rust simulator (`rust/pikanode`), validated against Showdown for the search, is not used in training.

## What they changed, with their own measured gains

- Several times faster before any Rust simulator: lockstep workers, central inference, learning and collecting at the same time (+24%), garbage collection frozen (+9 to 12%), bf16 learner (+18% rows/s).
- Later: shared-memory transfer (+7% on one card), last transformer block computed only at the positions that are read (+14%), simulator inside the worker process (+38 to 42%), stacked inference of old opponents with few shapes, bf16 inference, CUDA MPS.
- Learning from about half of the rows with unbiased weights: learner time -40%, 51,200 games at 50.09%.
- Failed for them: reusing rollout values (-0.47 points), only one active old opponent (-0.26, failed their gate), two cards for one run (22% slower).

## What we tried before

- bf16 on the A40 (November): 1.018 times as fast, skipped (`docs/thesis/runs.md`, G9qbf).
- Acting while learning (`--actor-stream`): 3,059 decisions/s on the A30, dropped after a failed drift check (`docs/thesis/runs.md`, G9p).
- Stacked old opponents: +13%, in use.

## Differences in what is learned from

- Theirs: self-play against itself and past versions, a pool of 20 recent versions, start from random weights.
- Ours: start from a network that imitates people. Games: about 50% self-play, 33 to 35% against 14 fixed networks (that imitation network and 13 of our own versions up to 2,995M decisions), 12 to 13% against about 2,400 old versions, 3 to 5% against simple bots. [Corrected 00:20Z after Astra's check: this line first said "against that same fixed imitation network".]
- Decisions per update: ours 43,000; theirs about 135,000 at bench speed [computed from decisions/s and cycle time].

## Not known

- How much of the difference in speed comes from the card and how much from the program.
- Whether more decisions, a larger network, or a different recipe explains the rating gap. We have played more games than the run in their table.
- A rented card costs money, which only the person can approve.
