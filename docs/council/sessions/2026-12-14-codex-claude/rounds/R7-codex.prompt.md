Round 7. HONEST landed at 63.44% [58.62, 68.25] (PRIZE); TRUE-TEAMS 65.31%; both-critics bound 66.88%. Read docs/council/sessions/2026-12-14-codex-claude/HONEST-RESULT.md.
Your forecasts were 60 [53, 67] and 65 [58, 72]: good. Read your R6-codex.md, then scripts/netv2_ledger/{DISTILL-PREREG.md,labels.py,distill.py,h2h.py,worlds.js}.
Label collection (31k roots) is running; nothing is trained yet. Read only, short CPU-only analysis allowed, no simulator, no cluster. About 30 commands.

1. AUDIT labels.py, distill.py and h2h.py for bugs that would void or bias the test (wrong sign, seat mix-ups, target construction, menu truncation by prior,
   held-out split, value anchor, train-mode dropout, seeds that make the two seats of a pair differ, anything else). file:line, severity, fix.
2. PREDICT the three h2h scores (primary beta 0.02, beta 0.05, control) with 90% ranges, before the result.
3. THE DEPLOYMENT. The real benchmark is Foul Play and the ladder, not our raw network. Honest search needs a Showdown Battle consistent with what a player
   sees, but in real play we only have the protocol stream. Spec the smallest importer that builds one: player stream → SideTracker (fastenv/js/tracker.js) → a
   Showdown Battle with our exact team (from the request) and a sampled opponent, with every piece of dynamic state that matters (HP, status and its counters,
   boosts, volatiles, side conditions, weather and terrain with turns, PP, tera, choice locks, last moves, fainted, active). Rank items by how often they matter
   and what a missing item costs. Say how to validate the importer cheaply (e.g. in-process: import from the stream and compare with the true Battle, field by field,
   on thousands of positions), and what the remaining risk is versus lookahead2's convert().
4. THE PARADIGM. If distillation transfers, what is the strongest training loop, given per-root cost (~60 forks + ~60 critic calls) and 1,700 decisions/s of PPO?
   Compare: (a) PPO plus honest-search Q as sibling control variates on a sample of decisions, (b) iterated distillation rounds (label → fine-tune → relabel with the
   new net), (c) search-in-self-play (the searcher plays the games, ExIt). Which compounds best, what breaks first, and what would make it stellar rather than incremental?
5. SCORE S1–S5 for "honest exact one-turn search at play time + iterated distillation".
At most 1,500 words, plain English, final message.
