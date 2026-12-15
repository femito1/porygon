Round 6. Read docs/council/sessions/2026-12-14-codex-claude/rounds/R6-claude.md, then R5-codex.md (yours). Code: scripts/netv2_ledger/{worlds.js,host.js,honest.py,oracle.py},
HONEST-PREREG.md, and src/porygon/lookahead2.py for our honest search that gained only ~0.8. Read only; short CPU-only analysis allowed, no simulator, no cluster. About 30 commands.

1. AUDIT honest.py + worlds.js for leaks or biases that could inflate or deflate HONEST: anything that still reads true hidden state (e.g. HP rescale, unseen-mon
   assertions, PP, Illusion, choice-lock, item reveal), how the focal tracker sees the world, uniform opponent forced switches, common random numbers across candidates,
   the selection effect of taking the max of noisy means (tau 0.01, 16 worlds), and whether the opponent-action head is a fair reply model. Name each issue with file:line and its likely sign and size.
2. PREDICT HONEST and TRUE-TEAMS before they land (90% ranges). Your bound forecast missed by 17 points; say what you got wrong.
3. EXPLAIN why lookahead2 gains ~0.8 when exact one-turn search with the same critic may gain ~20. Read lookahead2.py and find the concrete differences: engine (poke-engine
   convert quirks), payoff-matrix/Nash vs sampled reply, leaf timing, set sampling, menu, budget. Which matters most? Propose the cheapest test that splits them.
4. THE IDEA. Suppose HONEST lands at ≥ 60%. Then "playouts inside training" stops being a weak-teacher idea: an exact one-turn improvement operator worth ~10+ points exists.
   Design the training paradigm that turns it into a stronger NETWORK (so search on top keeps compounding), and that avoids why ExIt/distillation failed here before
   (weak teacher, hindsight leakage, off-policy drift). Options to weigh: (a) expert iteration with the honest one-turn operator as teacher; (b) using the operator's per-move values as
   low-noise advantages for PPO (Q-values for every sibling, attacking the 2.6% credit problem directly); (c) training the critic to be one-turn consistent (the drift slope ≈ 1).
   Cost per decision at 1,700 decisions/s; the honest search costs about 50-60 forks per decision. Give a one-day kill test and a forecast.
   If HONEST lands below 55%, say what you would do instead.
5. SCORE against S1–S5.
At most 1,500 words, plain English, final message.
