# Luck ledger: how much of what the network learns from is its own move?

PPO learns from the one-turn change in the critic's win probability, summed along a trace. That change mixes my
move, the opponent's simultaneous move, dice, and a remainder fixed by the true state (hidden teams and critic
drift). Only the first is a lesson about my move. This run measures the split.

**Design.** Self-play by the live G9q checkpoint named in `REGISTRATION.sha256`, both seats, temperature 1.
Seeds 8266010 to 8266013, 128 games each. Each joint decision is saved with probability 0.08. Each saved root is
forked 4 own moves × 4 opposing moves × 4 dice seeds, moves drawn from the policy with replacement. A fork runs to
the first seat's next decision, or the end, and takes the critic's win probability there (0, 0.5 or 1 at the end).

**Analysis.** Unbiased two-way random-effects components per root, averaged over roots. 4,000 bootstrap resamples of
games. λ = 0.754. The main number assumes the trace's later turns carry the same average variance:

```
              (mine + theirs + interaction + dice + offset) / (1 - λ²)
  gain  =  ───────────────────────────────────────────────────────────────
                       mine + dice / (1 - λ²)
```

This is the largest factor by which a perfect critic of (true state, both moves) could shrink the second moment of
the advantage. It is a ceiling. A fitted critic will recover less.

**Rule.** BUILD if the gain is at least 2 with a 95% lower bound of at least 1.5. KILL if the upper bound is below
1.5. WEAK otherwise. More than 2% incomplete roots, or any simulator error rate above 0.5% of forks, voids the run.

**Limits.** "My move" is measured in the critic's opinion, which may be wrong about sibling moves. The stationary
trace is an approximation. Passing does not show a stronger bot, only that there is noise worth removing.

**Amendment, 14 December, before any scored root was read.** Codex reviewed this rule in round 2 of the debate. The
verdict is now descriptive: BUILD means "there is noise to remove", and no training run follows from it alone. The void
limits are enforced in code. The first launch lost two of four shards to the host's process limit, so all four
shards restart with the same seeds. Only the excluded four-game smoke run had been read.
