# Turn loop: teaching the network what each move leads to

> **Superseded on 2026-12-20** by `docs/duels/2026-12-20-turn-loop/VERDICT.md`: do not build it.

Proposal, 20 December 2026. Nothing here is trained yet.

**In short.** Loops alone will probably not help us, and Jev does not fit. The idea worth testing is a network that thinks in turns: each loop must describe the board one turn further on, for each move it considers, against several kinds of opponent. Our simulator can supply those lessons cheaply.

## What we already know

| Idea | Evidence | Verdict |
|---|---|---|
| More thinking steps, nothing else | 8 layers judged who wins no better than 4: -0.17 [-0.43, +0.09] thousandths of a nat, on 20,000 new games | Bare loops are unlikely to help |
| A decision model such as Jev | It scores a position in one pass, as our own network does after billions of decisions of this game. It is weak when the answer needs several simulated steps: [33% right in one call, 98% when the correct outcome was written in](https://arxiv.org/abs/2610.24929) | No |
| Grok's first test: score the simulated next boards with our network | Already done. One turn of it beats the plain network by 5.6 points [2.0, 9.1] against Foul Play. Our live bot does it 8 turns deep | Passed, and online |
| Copy the search's choices into the network | Learnt by heart: 43.5% on training positions, 3.2% on new ones; the match gave 49.6% | Failed |
| Train a small model to read the imagined games instead of averaging them | Tried today on 16,383 stored decisions. Against an opponent it had not seen: +0.11 [0.00, +0.22], 0.00 and +0.07 points a decision over a simple threshold | Too small to build on |

The consequences of a move clearly hold information that the network misses. Copying the search's final answer did not put it there. The proposal is to teach the consequences themselves.

One correction to Grok: the +38 points is what perfect knowledge of the hidden teams would give. It is a ceiling, not a prize we can collect.

## The design

```mermaid
flowchart LR
  P[Position and one candidate move] --> L1[Loop 1]
  L1 --> L2[Loop 2] --> L3[Loop 3]
  L1 -.must describe.-> B1[Board after turn 1]
  L2 -.must describe.-> B2[Board after turn 2]
  L3 -.must describe.-> B3[Board after turn 3]
  L3 --> C[Choice between the moves]
```

1. **One loop is one turn.** The same block of layers is used again for each turn.
2. **Each loop has to describe the future.** Damage, faints, switches, Tera and winning chance, as a spread of possibilities, because the game has luck and hidden teams.
3. **The lesson is the difference between moves.** From one position the simulator plays several moves with the same hidden team and, as far as possible, the same luck. An ordinary game shows only the move that was played.
4. **Several kinds of opponent supply the replies.** The moves our search likes most are good against a copy of ourselves (+0.95) and bad against two other networks (-2.9 and -2.4).
5. **The choice must pass through the loops.** Otherwise the network can learn the lesson and ignore it.

It would not replace the search. A better network also plays every imagined turn inside the search, so a gain could count twice.

## What is new

Each part exists somewhere:

- [Looped Actor](https://arxiv.org/abs/2609.37432) repeats a shared block, in single-player puzzles and control tasks.
- [Look Ahead, Speak Once](https://arxiv.org/abs/2612.15943) makes each hidden step describe a future board and forces the choice through it. It needed both to gain. Its puzzles have one player and one certain future.
- [SkyNet](https://arxiv.org/abs/2603.27751) adds lessons about the outcome in a card game with hidden cards, but still searches.

I found no work that joins them for a game with luck, hidden teams, simultaneous moves and several kinds of opponent, and that teaches the difference between moves. That is a search of a few hours, not proof.

## Why it may fail

- A [small study in another game](https://arxiv.org/abs/2611.37965) compared giving a network its look-ahead as input with using it only as a lesson. The lesson alone did not recover the gain. Point 5 is our answer to that, and it is untested here.
- Describing the next board can be easy and useless: most of it never changes. That is why the lesson is the difference between moves.
- The network may learn the spread so blurred that the choice gains nothing.

## The test that can kill it

Three networks, same starting point, same positions, same amount of computing:

| Network | Loops | Future lessons |
|---|---|---|
| A, control | no | no |
| B, control | yes | no |
| C, the idea | yes | yes |

1. **Cheap test first.** Which network best tells the better of two moves, on new games, judged by true results against an opponent used in none of the lessons? If C does not beat both A and B, the idea ends there.
2. **Then matches.** C against its parent and against an outside opponent, first without search, then inside the search.

## Order of work

1. The running test of a third simulated opponent finishes. It decides which opponents the lessons use.
2. Rule and code are written, then attacked by Codex, before any training.
3. The cheap test runs on a machine that does not disturb the main training.
