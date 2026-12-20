# Arena games as a signal for DIVERSITY stage 2: DRAFT after Codex's review, not registered, nothing scored (2026-12-20)

**Status.** Done only if stage 1 says YES. It costs no training. It cannot say which opponents are worth training against: predicting a bot's moves well has no necessary
relation to learning well from it. Only win rates decide that. It gives one recommendation, frozen before stage 2 and tested there.

**Question.** Which blend of the players we can train against (our network, P4, G9s) best predicts arena bots from families that were not used to choose it?

**What it cannot show** (all from the review of 12-20)
1. A poor fit of every blend does not prove that a kind of player is missing: the blend, the temperatures or the reading of the logs can be wrong too.
2. Different weights can predict equally well, so the weights themselves may mean nothing.
3. The unit is the family of bots (about 10), not the game or the move. With 5 families to judge, only 5 wins out of 5 are evidence (p = 0.031).
4. The families used become development data. They are no longer an untouched judge of the bot.
5. The first hint (399 games) compared networks at different temperatures; at the same temperature our own network gives 9% of moves below 2%, not 15%. It suggested
   the idea and cannot confirm it.

**Data.** Public day files of pkmn.bot: 44,037 gen 9 random battles, 45 bots, 30 with at least 200 games. Out: our own bot, the 399 games, Foul Play and bots derived from
it, bots under 200 games. One family = one owner or code base. Families are drawn into CHOOSE and JUDGE by a fixed seed before any move is scored. A battle between a CHOOSE
and a JUDGE family is in neither. Scores are pooled over families, each with the same weight; no bot is modelled by name.

**Steps**
1. Simulate games with known blends of our three networks, write them as spectator logs, and fit. If the known weights do not come back, stop.
2. On CHOOSE, fit the weights over whole games: L(game) = sum_k w_k prod_t p_k(move_t | what a spectator could know), at temperature 1, where
   the training opponents play. The candidates are the real ones: the 13 old versions of the pool, P4, G9s. Report the range of weights that predict about equally well; if
   the best blend changes when one family is left out, recommend equal weights.
3. On JUDGE, compare once with equal weights: mean log loss a move, family by family. Not better in every family = the recommendation is equal weights.
4. Freeze one recommendation before any stage 2 result.
5. Stage 2 plays it against equal weights and against the control, fresh seeds, with an independent judge. It wins there or it is dropped.
