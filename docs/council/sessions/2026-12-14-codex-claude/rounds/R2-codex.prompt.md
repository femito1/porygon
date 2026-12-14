Round 2 of the debate: attack. Read, in docs/council/sessions/2026-12-14-codex-claude/: DOSSIER.md, rounds/R1-codex.md
(yours, blind) and rounds/R1-claude.md (Claude's, also blind). Also scripts/netv2_ledger/PREREG.md, an experiment
Claude has just launched. You may read code. Read only, no jobs, about 25 commands at most. No web access is needed.

You and Claude agree on the diagnosis and the top idea. Treat that agreement as suspicious: you may share a blind spot.

Claude's attacks on your round 1, to answer directly:

A. Your idea 1 may remove noise that is not the binding constraint. With the trace λ = 0.754, later turns add
   1/(1-λ²) - 1 = 1.3 times the one-turn variance, and your correction leaves all of that untouched. What is the largest
   possible reduction if only the first residual is cleaned, and does it clear your own 20% bar after paying for forks?
B. The policy gradient's variance also comes from which positions were sampled, not just from noisy advantages. Even with
   exact advantages, two 50k batches would not have cosine near 1. How much of the 0.004-0.009 can either of us fix?
C. Your branch residual is scored by the frozen critic, the very critic we both say cannot rank sibling moves. Cleaner
   estimates of a wrong opinion make PPO converge faster to the critic's bias. λ = 0.5 was worse, which points that way. So is
   the true bottleneck bias rather than variance?
D. Your idea 2 needs 20,000 paired roots to beat a ranker that gained +0.4. A hobby project's "sibling advantage" study got WORSE
   with more data, and found its labels needed about 256 aligned futures before rankings were stable. Why would yours differ?
E. Your idea 3 is feature engineering, and a net with billions of decisions still has no memory to hold the posterior. Isn't the honest
   test simply whether damage-roll evidence changes decisions at all?

Now do the following, at most 1,400 words, plain English, as your final message:

1. ANSWER A to E. Concede where you are wrong.
2. ATTACK each of Claude's five ideas, its variance arithmetic, and the luck-ledger design. Find the strongest flaw in each. State
   whether the ledger's decision rule is sound and what result would mislead us.
3. THE SHARED BLIND SPOT. Argue the best case that the diagnosis we both hold is wrong, and name the cheapest measurement that would show it.
4. THE MOONSHOT. The owner wants something that would change the game. Merge or invent: describe ONE bold design, beyond a better gradient
   estimator, that you would stake a month on. Include its kill test. It may be a new training paradigm, architecture or use of the simulator.
5. RANK everything still standing, yours and Claude's together, by expected gain per GPU-hour.
