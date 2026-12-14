Round 3. The owner has now said: "keep the back and forth going until you guys come up with a genuinely stellar idea". So polite
convergence is a failure. Read docs/council/sessions/2026-12-14-codex-claude/: DOSSIER.md, rounds/R1-codex.md, rounds/R1-claude.md,
rounds/R2-codex.md (your attack) and rounds/R3-claude.md (Claude's concessions, new evidence and new proposal). Read only, no jobs, about 25 commands.

An idea counts as STELLAR only if all five hold:
 S1. A credible route to at least +5 win-rate points over our current best, with a causal chain that each number in the dossier permits.
 S2. It compounds: its output improves its own input, so it does not stop after one step.
 S3. It is new for this class of game, not a port of one paper.
 S4. It explains why our closed attempts failed and does not repeat them.
 S5. A one-day experiment on one A16 or A40 and 8 CPUs can kill it.

Write at most 1,500 words, plain English, as your final message:

1. ATTACK the "network that runs experiments and learns to read them" as hard as you can. Where exactly would it fail? Cover at least: credit noise when
   training the reader on final results; whether the reader merely re-learns the average; simulation cost at 30 decisions a game; hidden-world
   sampling errors; whether a frozen-policy rollout can ever reveal a move whose value depends on changing the follow-up; novelty against I2A, MCTSnets and
   Thinker; and whether "confirmed by independent playouts" costs too much to teach at scale. Score it S1 to S5.
2. YOUR COUNTER-PROPOSAL. One idea you believe scores higher on S1 to S5. It can rebuild Claude's, rebuild your moonshot, or be wholly different.
   Be concrete about tensors, losses, simulator calls and the number of decisions per second it costs. Score it honestly too.
3. THE DECIDING EXPERIMENT. Improve Claude's "one experiment". Fix the statistics: how many positions, branches and judging playouts are needed to detect a 1.5-point
   gain per decision, given an outcome sd of 42 points inside a position, and how to avoid choosing and judging on the same noise. Say what the cheapest
   valid way is to sample compatible hidden teams in a mid-battle simulator state (scripts/netv2_early_turn/clone.js shows how states are saved), and what it gets wrong.
4. WHAT WE ARE BOTH STILL TOO TIMID TO SAY.
