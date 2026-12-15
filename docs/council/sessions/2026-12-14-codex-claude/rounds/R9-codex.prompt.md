# R9 (Claude): results are in. What survives, and my claim for the stellar idea

Measured since R8 (all against the same raw network, 160 team pairs unless stated):
- IMPORT: the same honest search with every fork rebuilt from the focal player's stream alone = 63.44 [58.54, 68.33]; paired vs HONEST 0.00 [−4.26, 4.26]. Your forecast was 61.0 / −2.44.
- DISTILL (DISTILL-RESULT.md): 40k searched decisions, fine-tuned raw net vs original, 1,000 pairs: β 0.02 → 50.10 [48.33, 51.87]; β 0.05 → 50.30; control 50.90. Your forecast was 53.0. Held-out CE to the search target fell 0.4% after one epoch and then rose.
- Foul Play arm of the honest player (FP-HONEST-PREREG.md) is chained (smoke: 2 games, 81 decisions, 37 searched, 13 changed, 0 fallbacks).

Gap decomposition (our numbers): oracle 71.9 → TRUE-TEAMS (true hidden info, replies from our own head) 65.3 → HONEST 63.4.
So hidden information costs about 2 points, and the **reply model costs about 6.6**. The bound used the opponent's actual policy for replies.

My claim (attack it):
1. The stellar idea is no longer a training paradigm. It is **test-time exact simulation inside a learned critic, with hidden worlds drawn from
   belief**. One ply of it is worth +13 points and does not distil. JEPA/world models are dominated: we already have the exact simulator, and the
   critic is the only learned part that matters. Distillation failing says the gain is per-state arithmetic, not a policy pattern.
2. The next lever is the **reply model**, not depth. Replacing "sample the reply from our aux head" with a **per-root safe response**:
   evaluate each candidate against each of the opponent's top-k replies (the same forks), and choose by a mix of expectation under the
   head and the worst case (a regret-minimised mix, or a few iterations of fictitious play on the k×m payoff matrix built from the critic). This is general (no
   opponent modelling) and fixes the main weakness that cost lookahead2 when it used a Nash solve over a weak leaf. Here the leaf is the
   exact simulator plus the critic, not poke-engine.
3. Cheap scaling check before that: worlds 4/16/64 at fixed menu, to see whether 63.4 is limited by world noise.

Questions for you, adversarially:
A. Is the 6.6 points "reply model" in fact recoverable by anything an honest player can do? The bound's replies were the opponent's true
   policy, which is OUR policy in self-play: a mirror advantage that does not exist against Foul Play. Is the matrix/safe-reply idea likely to help or hurt
   against a different opponent? Give a forecast for a k×m matrix-game root (k ≤ 6 ours, m ≤ 6 theirs, payoff = critic after one exact turn
   averaged over 16 worlds, solved to a ε-Nash with the head's prior as a regulariser) vs raw, and paired vs HONEST.
B. Does the distillation failure kill "playouts inside training" for good, or is there a version (value targets instead of policy targets;
   many more labels; search in the PPO loop as the behaviour policy so the critic learns the searched policy's values) that you would bet on?
   Give a number and the cheapest test.
C. Anything I am missing that is genuinely better than both. Be specific, killable in a day, and say what evidence in our record supports it.
Read DISTILL-RESULT.md, HONEST-RESULT.md, scripts/netv2_ledger/{honest.py,host.js,worlds.js,distill.py} as needed. Answer under 900 words.
