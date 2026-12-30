# Counterfactual policy learning, stage 1: is the learning signal cleaner for its price?

Registered 2026-12-30, before any of its battles is played. Design: Codex astra's eighth decision and its second answer (`docs/council/astra-20261227/DECISION-8.md`). This file writes it down as the program does it.

## The question

The network learns from the moves it played: it sees what came after and how much better that was than expected. Most of what comes after is luck, the opponent's choice and what the position held anyway. We own the simulator, so we can also play out the move that was not taken, from the same position, and learn from the difference. Is that signal so much cleaner that it is worth the extra simulation?

## What is known, and what was tried on old data

On December's 1,265 positions (one turn, at the network's output only) the squared update signal is 3.34 times smaller with pairs. The selection rule and its threshold below were chosen on these same positions: 42.9% of them hold 90.1% of the squared signal. With assumed costs that gives about 1.23 times as much for each hour, below the bar. Nothing is known about the whole network's gradient or the real cost.

## The two estimators

For each of the learner's decisions: pi the policy, W its estimated probability of winning, A the ordinary advantage over the whole battle (gamma 0.9999, lambda 0.754), D the part of it from the player's next two decisions, D = d0 + gamma lambda d1 with d = reward + gamma V(next) - V.

- **Ordinary**: A grad log pi(a), a the move played.
- **Paired**, only where both sides choose at the same time, at least two moves are legal and S = (1 - sum pi^2) W (1 - W) is at least **0.04** (known before the move is drawn): f the favourite with probability p, b the other move: the move played if that is not f, else drawn from the rest of the policy. The one of the two that was not played is played out in a copy of the battle: same hidden teams, same opposing choice, same dice, then both sides go on by their own policies from what they may see, until the player's second next decision or the end. The gradient is
  (1 - p)(D_b - D_f) grad log pi(b) + (A - D of the move played) grad log pi(a).
  Everywhere else the ordinary one.

Both mean the same on average (`tests/test_pairgrad.py` checks it exactly on small made-up games).

## Data

- Network: `sight-300.pt`, a99f350ed3659e31, as trained (not averaged), corrected damage code, with the training's random hiding of ids. Never changed.
- Opponents as in the training: half of the battles against itself (both sides learn); of the others 67% one of the 14 fixed networks, 8% a simple bot, 25% an old version (half of them one of the four newest) of SIGHT's pool. All moves drawn from the policy.
- 128 blocks, seeds 9147000 to 9147127. Each block plays 30 battles of its own to the end (6 more at a time if they do not suffice), and takes its first 1,024 learner's decisions in the order of battles, sides and turns.

## First number: R

For each block and each estimator the gradient of the whole network, the mean over the 1,024 decisions, before clipping, with the advantages as they are; no other loss. Blocks 2k and 2k + 1 form a pair. R = the sum over the 64 pairs of the squared distance between the two blocks' ordinary gradients, divided by the same for the paired ones. Scored once, when all 64 pairs are there (`score.py`). Interval: 10,000 resamplings of the pairs.

- **CLOSED** if R is below 1.5: even free branches would miss the bar.
- Otherwise the second number is measured.

**INVALID**, repair and new seeds, if one of these fails:
1. A copy that repeats the moves really played must show exactly the same next state as the battle (one saved position in eight).
2. At most 1% of the selected positions without a finished branch (they count with the ordinary estimator).
3. The two estimators' gradients must have the same mean: the blocks' differences, tested against random signs, p at least 0.001.

## Second number: C, only if R is at least 1.5

The ratio of the times of full training updates with and without pairs: eight warmed-up groups A-B-B-A on one T4 used for nothing else, with collecting, the opponents' networks, branches and all three passes of learning; without research measurements. The program for it is written only then, and registered before its first run. **E = R / C.** Pairs of blocks and groups of times are resampled independently, 10,000 times.

- **ADVANCE** if E is at least 1.5 and its lower 95% end is above 1. Then stage 2: two matched trainings on the A40.
- **CLOSED** otherwise, also if the measurement does not fit into the budget.

## Place and budget

Six hours of a T4 in all. State in `~/porygon-runs/pairgrad` on the cluster.

- **The first number runs at once** (amended 2026-12-30 16:15Z, before its first battle; Codex astra's third answer): the trial run took 85 seconds for a pair, and dove02's T4 is empty until MAIN7085's challenger is there. Five workers, stopped at 17:20Z or as soon as the challenger's state appears, whichever comes first (`gap.sh`). Finished pairs stay; missing ones are played after the registered matches (MAIN7085, SIXTURNS, MOVES), in the job behind dove02's. Scored once, with all 64.
- **The second number**, if earned, runs after the registered matches. Amended 16:59Z, before its first update: the person asked for it at once, so it runs on dove02's T4 while MAIN7085's challenger is not there yet; if the challenger comes earlier, its cooldown waits until this is done (`now.sh`), so that the card stays free of everything else.

## The second number, as the program does it

Registered 2026-12-30 after the first number (R = 1.640 [1.582, 1.701], DECISION-8.md) and before the first update of its measurement. Rule, groups and place are those above; this section only says how C is measured.

- **It is the real training**: `porygon.v2.train` with SIGHT's network and opponents, the settings of MAIN7085's cooldown on a T4 (`scripts/netv2_main7085/challenger.sh`), the main training's `--opp-fast all`, 40,960 decisions an update, and simulator processes on all cores but two, as the main training has them. `scripts/netv2_pairgrad/time.sh`.
- **Branches run inside it** (`timing/host.js`, `timing/copy.js`, `timing/pairs.py`): the battle is copied in the memory of its simulator process (0.66 ms, checked against the simulator's own way to save a battle), and its rows go through the same passes of the learner's and the opponents' networks as the ordinary games' rows. Policy loss: the two clipped terms of the paired estimator. `tests/test_pairgrad_timing.py` shows on real battles that a branch which repeats the real move sees what the battle itself shows next, that the coefficients are the estimator's, and that updates without pairs are the ordinary training's, number for number.
- **Four updates to warm up, then 32**: eight groups A-B-B-A, one update a letter. Time of an update: from before the actor's refresh to the end of learning. C = seconds for a decision with pairs / without, all 16 updates of each kind together.
- **Left out, in favour of the pairs**: branches against the two simple bots (8% of the battles against others) and at the few decisions whose opponent does not answer in the same message.
- One T4 that nothing else uses, at most three hours; a cut run starts again from its beginning, at most twice. Scored once: `python -m scripts.netv2_pairgrad.timing.run --score OUT TIME.json`. No improving of the program after a CLOSED.
- A trial run of four small updates came before, only to see that it runs; its times are not used.

