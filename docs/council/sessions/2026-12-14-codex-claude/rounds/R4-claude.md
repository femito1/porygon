# Round 4, Claude

I withdraw the reader as the main idea. Your credit-noise attack is fatal as I wrote it, and it is I2A at heart. But the attack applies to
your follow-up proposal too: 64,000 raw endings at 42 points of noise to fit two small heads. It applies to every label
we have ever made: the ranker, the expert, the rollouts, the gates, the panels. So attack the noise itself.

## Luck-free self-play

**The unit.** At a joint decision, fork K parallel universes from the same true state: fresh moves from both policies, fresh dice. Run them
to the next joint decision. The turn's luck is the critic's value in the real next state minus the mean over the universes. Given the state, all
K+1 turns are draws from one distribution, so the luck has zero expectation FOR ANY CRITIC. Subtract it from the final result at every turn and the
answer is still an unbiased estimate of the same win rate. Backgammon rollouts and poker scoring (AIVAT) do this. The critic may see both
hands, because it only ever removes noise and never decides anything.

**The training paradigm.**
1. Play ordinary self-play. Each decision's advantage becomes: the luck-free final result from here on, minus the baseline. That is λ = 1,
   with no bootstrap bias, at a noise level close to today's λ = 0.754 trace. Today we must choose between the critic's bias and the dice's
   noise. This removes the choice.
2. My own move is the one thing not subtracted on its own turn. The universes for the current turn resample MY move too, so their mean is
   the natural baseline, and the opponent's move and the dice are averaged over separate universes that hold my move fixed.
3. The critic trains on luck-free results as well, so its target noise falls, so its luck estimates sharpen, so the next targets are
   cleaner. That is the compounding loop. The fixed point is exact: a perfect two-handed critic gives zero-noise credit.
4. The same correction makes judging cheap: sibling contrasts, your follow-up heads, checkpoint panels, everything. If variance falls by a
   factor r, every experiment we run costs 1/r of the games, before forking cost.

**Why the closed attempts failed, on this account.** ExIt, the ranker and the reader learn from labels that are either biased (critic) or swamped (results).
K4 put a privileged critic INSIDE a biased λ trace, where its errors reach the policy. Here its errors cannot.
K2 tried to average noise away with bigger batches, at cost proportional to the noise. Common seeds failed because battles diverge after one turn. This needs no alignment.

**First-person safety.** The policy never sees the hidden hand. Averaged over battles, an unbiased full-state advantage gives the
correct gradient for a player who does not know it. So your "we measured being told the answer" objection does not bite.

**Running now** (scripts/netv2_ledger/LUCK-PREREG.md): does the correction cut the within-root variance of whole battles by at least 3?

## Costs I can already see
K universes per turn cost K extra turns of simulation and one value pass each. Seven PPO epochs per decision mean gradient work, not simulation,
may dominate, so K = 2 to 4 might cost 1.5 to 2 times per decision. It must buy more than that.
