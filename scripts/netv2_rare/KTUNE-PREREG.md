# KTUNE: how many playout pairs should a label get?

Asked for by the user on 2026-12-19: K = 8 in RARE was a setting nobody had justified. Plan by Claude, attacked by Codex (audit R78). RARE itself, the running fork and its rule, does not change: this decides how the NEXT labels are made.

**Seen when this was frozen (18:15Z).** No learning number. Of the cost run, the first two of six waves of the OLD generator: 6 more pairs (K 2 -> 8) add about 48 s to about 182 s, so c0/c1 is near 20, not the 4-7 (Claude) or 8 (Codex, who predicted K* = 12, range 7-20) guessed before. So steps 2 and 3 are blind, step 1 is not.

**Known before (RARE-LABELS.md).** 0.326 of a label's variance at K = 8 is real: true spread tau about 13 points, one pair's noise sigma about 53, sigma^2/tau^2 = 16.5. Share of the true variance explained on unseen games at K = 8: 1.7% at 10k lessons, 2.7% at 40k, 4.5% at 81k, 6.3% at 162k.

**Model.** If learning depends on N and K only through N / (1 + rho/K), and a position costs c0 and a pair c1, then at a fixed budget

    K* = sqrt(rho * c0/c1)          rho = sigma^2 / Var(what the network does not explain) = 17.6 from the labels alone

rho from the labels takes everything unexplained as unlearnable and ignores that noisy rows may weigh more in training (Codex), so rho is also measured from learning itself.

**Step 1, cost.** `ktune_cost.sh`: six processes as in production, same seeds for every K, K = 2, 8, 32, then other seeds in reverse order. Cost = wall time of a wave over its usable positions (rows that PairSet accepts).
(a) the generator that made the labels; (b) the better one (`roots.py --park`): games wait at their root, 16 roots are searched together, and a game ends at its root instead of being played on for nothing. Checked: same seeds give the same 71 of 71 rows, results included.
The decision is about (b), the one the next labels will use.

**Step 2, learning** (`ktune_feats.py`, `ktune_learn.py`, `ktune_fit.py`; stored labels). The new-head learner (5.6% against 6.3% for the last block) on saved features, so that a cell gets 12 draws instead of 3 runs.
K = 1, 2, 4, 8 at N = 20k, 40k, 81k, 162k; within a draw all K share positions, batches, first weights and nested pairs; two learning rates and the stopping moment chosen on validation games; the number of steps depends on N only. Test games: all 8 pairs.
Intervals: 300 resamples of test games and of draws. Primary: share of the true variance explained. Secondary: true delta of the 5% of moves it likes best, the number that would win games.
Control: K = 8 at N = 162k must give about 5.6% (4.6 to 6.6), otherwise the learner is wrong and nothing is concluded.
Made-up data, true rho 4 and 16: the fit gives 3.6 [2.7, 5.0] and 9.4 [5.8, 17.8]. The interval held the truth both times, the estimate leaned low; a low rho speaks for a LOW K, so a finding "K above 8" is not caused by this lean, a finding "K below 8" could be.

**Step 3, above 8.** Stored labels stop at 8. If the rule below says K > 8, the same positions get 8 more pairs (new dice, same a and b) and K = 16 is compared with K = 8 directly, same learner and test games, before K > 8 is called measured and not extrapolated.

Details, fixed 19:25Z before any extra pair was read (`ktune_learn.py ... MORE_GLOB`): cost (b) came out as c0/c1 = 16.7 in both blocks, so K = 16 on 0.755 N positions costs what K = 8 on N costs. N = all training positions with 16 pairs, their half and quarter; 12 draws; K = 8 takes a random 8 of the 16. Numbers: share of the true variance and true delta of the top 5%, K = 16 minus K = 8 at equal cost, test games and draws resampled together, the top 5% chosen again in every resample. The largest N decides: interval above 0 means K = 16 is better, below 0 means K = 8 is, otherwise the difference was not measured and the model's 14 to 15 stays an estimate. Check first: old and new pairs of a position must correlate at about 0.33.

**Rule** (savings = part of the budget that the best K saves against K = 8, from rho measured by learning and cost (b); interval from the resamples of rho and the spread of the waves):
- lower bound above 5%: K = 8 is WRONG, use the best K.
- upper bound below 5%: K = 8 is fine.
- otherwise OPEN: no claim; the next labels use the best point estimate.
- If the model misses (rms error of log share above 0.15), only K that were measured at equal cost are compared.

Whatever wins is not a claim about playing strength. If no K makes the secondary number differ from zero, K is not what holds these lessons back, and that is reported as the main finding.
