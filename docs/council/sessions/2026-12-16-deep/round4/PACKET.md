# Council round 4, 2026-12-16. Read-only; print the full answer (at most 800 words) as your final message; write no files. No web.
Repository: current directory. Goal: the strongest Gen 9 random-battle bot on pkmn.bot (45 s clock per decision, one battle at a time, opponents are other bots). Today: about 42% wins, rating 1490; best there 1636.

**Facts, all measured by us (docs/council/sessions/2026-12-16-deep/*.md, docs/thesis/results.md):**
1. Playout search (scripts/netv2_ledger/deep.py): 64 sampled worlds, both sides played 8 turns by the full 5.8M-parameter network from their own views, mean of the critic. Beats the raw network 64.85%, the one-turn search 57.90% on the same 1,000 pairs: +6.95 [4.57, 9.33]. In that test the opponent is the network that the search predicts with. Foul Play match on it is half done. Live switch planned today.
2. Depth pilot (true values of every move by 128 true battles): 4 to 16 turns are equal, playing to the end is no better. Doubling worlds at depth 1: +0.03. So compute is not the limit: we use 1-7 s of 45 s.
3. A player who knew the true value of each move would gain +38 points per game over one-turn search; 8 turns gets +11 of it. Running now (scripts/netv2_belief): how much of the rest is the opponent's hidden sets (seen Pokemon / unseen Pokemon).
4. Worlds are drawn from set frequencies consistent with REVEALED moves/item/ability/Tera only (scripts/netv2_ledger/worlds.js). Nothing is inferred from damage, speed order or which moves the opponent chose.
5. Running: 340 x 30 self-play games labelled by a 32-world 4-turn search, to train the policy on (scripts/netv2_distill2/PREREG.md). The same idea with one-turn search was null. PPO self-play training goes on at about 5.0B decisions; strength gains per billion have become small.
6. Tools: exact Rust simulator (~125 us per choice with trackers), network ~0.1 ms per view in batches. About 70 CPU cores, 2 T4, A16, A40, A30. No money.

**Rules.** No modelling of one particular opponent, no training on other bots, only honest information at play time, results must be large enough to mean something.

Do not repeat known ideas without a reason why they would now work. Your seat:
