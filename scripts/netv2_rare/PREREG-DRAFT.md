# RARE: teach the network the moves it dismisses, with a signal its own prior cannot shrink (DRAFT, not registered)

Draft 2026-12-18, after BLIND (REAL: docs/council/sessions/2026-12-16-deep/BLIND-RESULT.md) and Codex's design (audits/R61-blind-fork.md). Nothing has run.

**Why the network keeps dismissing better moves.** In policy-gradient training a move's logit moves, in expectation, by π(a)·A(a): a move at 1% learns a hundred times slower than one at 100%,
whatever its advantage (Mei et al. 2020, the plateau of softmax policy gradient). Exploring more does not help once the importance weights are right; it only lowers the variance.
The hidden assumption removed here: that the policy-gradient signal is a fair judge of rare moves.

**Labels, critic-free** (`scripts/netv2_rare/roots.py`, on a separate allocation, never inside a training job):
1. Self-play games of the frozen start net S against itself at temperature 1 (the training temperature); one seat per game, one decision chosen at random between turns 3 and 30 among requests with at least 2 legal actions.
2. Candidate a: among the legal moves with π_S(a) < 1% at temperature 1, the best of a cheap playout search (16 worlds x 4 turns, critic of S). The critic only proposes; it never labels.
   A comparator run picks a uniformly among the rare moves on the same roots (same seed), to measure what the critic's choice buys.
3. Reference b: a sample of π_S at temperature 1. If b = a, the root is dropped and counted.
4. From the TRUE battle (terminal.py `real=True`), K = 8 continuations of each, to the end, both sides S at temperature 1, the same dice and first reply for a and b in each continuation.
   Label Δ = mean over the K pairs of (result after a − result after b), result 1 win, ½ tie, 0 loss. Kept also when negative.
   A row is dropped if a world refused either forced first choice or a battle did not end.
5. Each row: the focal observation, a, b, Δ, d₀ = z_S(a) − z_S(b) (logits), the K results of each. One JSON-lines file per generator process; training reads a frozen list of finished files.

**Loss** (`train.py --rare GLOB --rare-coef C --rare-batch 256 --rare-kappa 2`): each PPO minibatch adds C · mean(u²/(2κ) − Δu), u = z(a) − z(b) − d₀, over B rows (train split; 5% of games held out and only monitored).
The gradient on the logit gap is −Δ at the start and zero at u = κΔ, the log-odds shift of KL-regularised policy improvement (Codex R62). It does not contain π(a).
C: 0.10 x the median ratio of PPO's gradient norm to the (unweighted) rare term's, on 12 calibration updates at C = 1 from S (diag/rare_gnorm_ppo, diag/rare_gnorm; run_fork.sh).

**Arms**, both from the same G9q checkpoint (S = `ckpt_05385020676.pt`, sha 90743d7f…, also the label net), optimizer state, constant lr 7e-5, the same PPO recipe as G9q, the same label shards in the same order, for N = 64M env steps, one after the other on the A40 while G9P4 is parked:
- `rare`: C = 0.1 (to be set by the smoke: the new term's gradient norm about 10% of PPO's).
- `control`: C = 0 (the rows are loaded and monitored, nothing else).

**Test** (one look, frozen endpoints at N):
- Primary: raw networks at temperature 0.5, seat-swapped pairs on the same teams, `rare` and `control` each against P4 (human clone on data G9q never trained against; P3 is in G9q's frozen pool), 20,000 pairs per arm.
  Score: rare − control, joined by pair, 95% interval of the within-pair differences (half-width about 0.7 points).
- Diagnostic: the same against P3, 4,000 pairs per arm.
- Learning check (no rule): held-out rows' agreement sign(u)·sign(Δ) and the mean probability of a, against the train rows (memorising, as DISTILL2 did, shows as train ≫ held out).
- Secondary: BLIND rerun on 1,000 held-out arena games with each net: share of blind picks, and the blind gain to the end.
- Tertiary: Foul Play at 200k iterations, raw, 500 pairs per arm (time allowing).

**Rule:** PASS if the primary lower bound is above 0 and the estimate at least +1 point; then the search with the `rare` net is tested (FPMIX-style against Foul Play, then the arena).
Futility: primary upper bound below +1. Collapse stop: entropy below 0.50 or ptop above 0.60 for 5 monitored updates in a row (G9q's guards). Anything else: OPEN.

**Known limits** (Codex R63): roots come only from games that reach the drawn turn (long games weigh more); the Rust simulator does not carry the count of fainted teammates (Supreme Overlord, Last Respects, Revival Blessing: label noise in those positions).

**What it cannot show:** the labels come from S against S; a move that only beats S's own replies would be learnt as good (exploitation of the self-play opponent). The outside opponents and Foul Play decide.
