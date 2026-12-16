# Council round 3, 2026-12-16. Read-only; print the full answer (at most 700 words) as your final message; write no files.
Repository: current directory, HEAD. Goal: the strongest Gen 9 random-battle bot. Live on pkmn.bot: 138-189, rating 1490; the best bot there (1636) beats us 64-22.

**New fact.** docs/council/sessions/2026-12-16-deep/DEEP-RESULT.md: playout search (scripts/netv2_ledger/deep.py: 64 sampled worlds, both sides played by the full 5.8M network from their own views, critic mean over 8 turns)
scores 66.56% against our raw network; the one-turn search now online 56.25%. +10.31 [7.39, 13.23], 640 pairs. Depth 1 with the same worlds: 61.09. The opponent in this test IS the network the search predicts with.
Running: confirmation (1,000 pairs), Foul Play on the teams where raw scored 61.01 and one-turn search 66.57, and a pilot comparing every depth up to the end of the battle by the true value of its picks (scripts/netv2_terminal/PREREG.md).
**Tools.** rust/pikanode: exact simulator, ~125 us per choice including our JS trackers; network ~0.1 ms per view on a T4 in batches of 512; one 8-turn decision with 64 worlds takes 2-4 s on a shared T4. The arena allows about 20 s a move.
Compute: about 70 CPU cores, 2 T4, 1 A16, 1 A40, 1 A30 (A40 and A30 also train by PPO). No money without the user.
**Closed earlier** (docs/thesis/results.md): distilling the ONE-turn search into the network (null; its teacher was much weaker), refitting the critic on search games (null), more worlds for one-turn search (null), learned eval in poke-engine MCTS.
**Rules.** No modelling of one particular opponent, no training on other bots, honest information only, results need enough games to mean something.

Your seat:
