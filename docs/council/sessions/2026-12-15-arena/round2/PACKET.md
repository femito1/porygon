# Round 2. Read first: docs/council/sessions/2026-12-15-arena/DOSSIER.md, all of round1/, scripts/netv2_ledger/DEEP-PREREG.md
Repository: /home/nand/Documents/personal-projects/ShowdownAgent. Read-only. Do not write files, do not run anything heavy (the laptop has 1 GB free). Print your answer as your final message.

Goal: be the strongest gen9 random battle bot on pkmn.bot (we are about 1480; the top is about 1640) and then beat Jaxcalibur. General strength only: no modelling of a specific bot, no copying of other bots' moves.

## What changed since round 1
- The DEEP screen (one-turn BASE against 1, 4, 4 + replacements, 8 turns of two-player playouts, 640 paired games each) is running. No result yet; do not assume one.
- Checked by us: pikapro (MIT, Rust; source in /tmp/claude-1000/s/776788380309/scratchpad/pikapro) plays gen9 random battles draw for draw like Showdown, claims about 300 times its speed, has cheap forks, per-player
  Showdown logs and a public `BattleState` (crates/pikapro/src/state.rs). So a sampled world could be written into it, and our JavaScript tracker and encoder could read its per-player log unchanged.
- Confirmed by us: the encoder shows an opponent's removed item as "unknown, may still be there", and weather age is always about 0. The network was trained with both gaps.
- Costs today: Showdown itself is most of the cost of DEEP. The network does 7.5k to 13k evaluations/s on a T4.

## Claude's proposal, to be attacked: FASTROLL
1. Put the sampled worlds into pikapro, so simulation costs almost nothing.
2. Distil our own policy into a very small network (10 to 50 times cheaper per decision) used only to continue playouts for both sides. The full network keeps proposing the root moves and the opponent's first reply.
3. At each decision use the 20 s that the arena allows for hundreds to thousands of playouts to the real end of the game (or to a late turn with the critic), with sequential halving over the 3 to 5 plausible moves and common random numbers.
   Reason: at turn 5, 12 terminal playouts per move gained +2.7 points [0.5, 4.9] from ONE changed decision, where one-turn search gained +0.2. Our critic ranks sibling moves poorly; real endings do not need it.
4. Compounding: the same machine labels moves with paired terminal results in training positions. The big policy is trained on those gaps, the small one is distilled again, and the next round plays better endings.
   (Earlier distillation of ONE-turn search labels into the policy gave nothing.)
