# DIVERSITY, stage 1: rules fixed before any run starts (2026-12-20)

**Question.** Does replacing the 13 old versions of the bot in the training pool by one kind of stranger raise the win rate against **another kind that this
training did not add**? The reasons are in PLAN.md. Nothing here trains on or tunes to Foul Play.

## Runs
- Start: S = `council/rare-20261218/S-ckpt.pt` (5,385,020,676 steps, sha 90743d7fd5803e2a). Length: 20,000,000 further decisions. Code and flags: the `control` arm of
  `netv2_rare/run_fork.sh` (tree, pinned pool, rare coefficient 0, evaluation off), with the card-memory settings of `run_repeat.sh` (cache 96 + 464).
- A block = one training seed, 9122100 + b, for the three arms. Only the 13 files `frozen/best-*.pt` differ, under the same names, 13 loaded files in every arm:
  - **O**: unchanged. **H**: each is P4 (sha 48926a2c88fe, trained on human games). **S**: each is G9s (sha f0cacfd680b2, trained from random weights).
- P3 stays in all arms. All runs on Tesla T4 cards with the same number of processor cores; the order of the arms rotates from block to block.
- The network that plays is the run's `final_model.pt`. No earlier run is reused.

## Matches
Raw networks, temperature 0.5, code of `netv2_rare/drift.sh`, 20,000 pairs a cell (each pair: same teams, sides swapped). Cells of one block share one team seed,
8300000 + 1000 b; blocks never share teams, so luck with the teams is part of the spread between blocks.
- Deciding cells: O vs P4, O vs G9s, H vs G9s, S vs P4.
- Others: H vs P4, S vs G9s, H vs O, S vs O, and O, H, S vs G9P4 (sha d4cab2e4988a).

## The number and the rule
Per block, in points of win rate: L_b = [ (H - O) vs G9s + (S - O) vs P4 ] / 2.

1. Blocks 1 to 5 are all trained and played first. s = standard deviation of L_1..L_5 (4 degrees of freedom).
2. n = max(5, ceil((2.132 + 0.941)² s² / δ²)), at most 16, with **δ = 1 point**. The script prints s and n only; if n > 5 it does not print the mean, and blocks 6..n are run.
3. With all n blocks: M = mean of L_1..L_n, h = 2.132 s / √n, s still that of the first five (Stein 1945).
   - **YES** if M - h > 0. **NO** if M + h < 1. **OPEN** otherwise. If both hold: YES, and reported as smaller than 1 point.
4. YES means that the gain carries over **on average** over the two directions. "In both directions" is said only if each half of L has mean - 2.132 s' / √n > 0.
5. A YES is **blocked** (no stage 2) if any of six numbers is clearly below 0: H or S head to head with O minus 50; H or S minus O, both against G9P4; either half of L.
   Clearly: mean + 3.961 s' / √n < 0, where s' is that number's own spread over blocks 1 to 5 and the mean is over all n blocks. 3.961 is the Student value (4 degrees of
   freedom) that shares a 5% chance of a false block between the six.

Simulated error rates (stein.py; 20,000 experiments a case): wrong YES at zero gain 5%; YES at a true 1-point gain 97% or more for a spread of 0.47 between runs, 88% at 0.70,
74% at 1.03; wrong NO at a true 1-point gain 5% or less.

## How each result will be read
- (H - O) vs P4 and (S - O) vs G9s show whether training on a stranger taught anything about that stranger. NO together with a clear gain here: it learned the stranger and the
  lesson did not carry over. NO without such a gain: this dose taught nothing, and the question stays open for longer training.
- The two halves of L are reported apart. If only one is clearly above 0, that is said; the rule does not change.
- A YES covers these two kinds of stranger, raw networks and 20M decisions. It starts stage 2 (the mix); it puts nothing in the live bot.
- Checkpoints at +5M, +10M and +15M may be played later to see the trend. They decide nothing.

## Failures
- Cut off or crashed: continued from its last regular checkpoint, same seed, without the pool snapshots made after it. Reported.
- A collapse stop (entropy above or below its limits, or too many near-certain choices): the network at the stop plays as that run's final. A pool alarm is a fault: nothing
  of that run is kept and it starts again from S, same seed. No run is dropped.
- A score counts only if score.py has checked networks, seeds, teams, settings, code and winners of every shard.
- More than 1% void games in a cell: the cell is replayed once on team seed + 500, and the replay counts.
- No score is computed before every deciding cell of blocks 1 to 5 exists. No arm, seed, length, judge or threshold changes after the first run starts.

## Change of 2026-12-24, before any score was computed or seen
Shard 5 of b02 O-G9s crashed three times, and block 2 stopped there. Cause: in a position where the match program finds no legal move for a player, the network gives every
move the lowest number a float can hold; divided by the temperature 0.5 it overflows, and the probabilities are not numbers. The program's own fallback (any move, with equal
chances) only worked at temperature 1. The caught position: Ditto, the last one standing, copied a Hisuian Zoroark disguised as Tauros, so its moves are not in the program's
list. Any choice there becomes a valid or the default one in the simulator, for either player.
- Repair: one line in `scripts/wsp/spd_h2h.py` keeps the value at that lowest number, so the fallback works as written. On 200,000 made-up rows with a legal move the
  probabilities are the same bit for bit.
- Shards finished before stay: a shard that met such a position could not finish, so none of them did. Replaying with the old code until a shard gets through would drop such
  games; that is not done. Shards that start from now on use the repaired program; `score.py` accepts exactly these two versions of it, with the same simulator.
- Networks, seeds, teams, sizes, threshold and rule are unchanged.
