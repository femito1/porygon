# RARE: teach the network the moves it dismisses, with a signal its own prior cannot shrink

Registered 2026-12-18, after BLIND (REAL: docs/council/sessions/2026-12-16-deep/BLIND-RESULT.md) and three Codex rounds (audits/R61-blind-fork.md: R61 design, R62 attack, R63 code review), before any training step. Label generation runs since 02:59Z; no label has been looked at beyond the smoke's 51 roots.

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

**Label set**: frozen once by `freeze.sh` (complete lines only; each file's config must be net S, `--pick critic`, `--pairs 8`), the counts written here at the freeze; nothing is added later.
When (added 2026-12-18 03:55Z, from root counts only, no label read): at the first check after the complete critic roots reach 300,000 (the size B = 64 was chosen for), and at 18:00Z on 12-18 at the latest
(both arms must end before the A40 allocation's stop at 12-20 07:30Z). An earlier plan to freeze at ~10:00Z would have given ~150,000 rows, about twenty passes, which drifts toward DISTILL2's memorising.
**Frozen 2026-12-18 18:00:00Z (the cap, not the size), before any training step: 217,531 complete critic roots in 26 files** (seeds 101-106 and 201-220, each used once; LABELS.txt holds the checksums; no label was read).
That is 73% of the 300,000 aimed for: about 206,700 training rows after the 5% held out, so about 14.5 passes instead of ten. Nothing else changes. The held-out agreement (learning check below) shows whether it memorises.

**Loss** (`train.py --rare GLOB --rare-coef C --rare-batch 64 --rare-kappa 2`): each PPO minibatch adds C · mean(u²/(2κ) − Δu), u = z(a) − z(b) − d₀, over B = 64 rows (train split; 5% of games held out and only monitored).
B = 64, not 256: 64M steps are ~1,560 updates x 30 minibatches, so 64 rows a minibatch is ~3M draws, about ten passes over a set of ~300,000 rows; 256 would be forty (DISTILL2 memorised).
The gradient on the logit gap is −Δ at the start and zero at u = κΔ, the log-odds shift of KL-regularised policy improvement (Codex R62). It does not contain π(a).
C: 0.10 x the median ratio of PPO's gradient norm to the (unweighted) rare term's, on 12 calibration updates at C = 1 from S (diag/rare_gnorm_ppo, diag/rare_gnorm; run_fork.sh).

**Arms** (`run_fork.sh`, from `runs/g9/INLINE_CMD` on the A40 while G9P4 is parked; it resumes by itself), both from the same G9q checkpoint (S = `ckpt_05385020676.pt`, sha 90743d7f…, also the label net) with its optimizer state and counters,
G9q's recipe (the args stored in S; constant lr 7e-5, fp32), G9q's own code (src-24c633f + the hook only, `train-24c633f.patch`; G9q's fastenv/js), the same `--seed`, the same starting pool (G9q's snapshots up to S0 and its 14 frozen nets, POOL_MANIFEST.txt, checked before each arm), to which each arm adds snapshots of itself every 2.5M steps as G9q does (so the opponents diverge by design: part of the treatment),
in-training evaluation off (so no new best_model enters the frozen pool in either arm), N = 64M env steps each, `rare` first.
An arm's endpoint is its final_model.pt only if the trainer ended cleanly at N (counters within one rollout above S0 + N) with no guard trip; anything else is no endpoint and no verdict (run_fork.sh):
- `rare`: C from the calibration.
- `control`: C = 0 (the rows are loaded and monitored, nothing else).

**Test** (one look, frozen endpoints at N):
- Primary: raw networks at temperature 0.5, `rare` and `control` each against P4 (`pkmnbot/P4.pt`, sha 48926a2c…; human clone on data G9q never trained against; P3 is in G9q's frozen pool), 20,000 duplicate pairs per arm,
  `scripts/wsp/spd_h2h.py run --a v2:ARM,temperature=0.5 --b v2:P4,temperature=0.5 --format gen9randombattle --seed 121820` (the same pairs and teams for both arms).
  Score: `score.py RARE_DIR CONTROL_DIR 20000`: rare − control joined by pair (seeds checked), 95% interval of the pair differences (half-width about 0.7 points); all 20,000 pairs complete in both arms.
- Diagnostic: the same against P3 (`runs/pretrain/P3-g9-s2.pt`), 4,000 pairs per arm, seed 121821.
- Comparator (no rule): Δ of critic-picked against uniformly picked rare moves on the roots both kept (`council/rare-20261218/uniform`).
- Learning check (no rule): held-out rows' agreement sign(u)·sign(Δ) and the mean probability of a, against the train rows (memorising, as DISTILL2 did, shows as train ≫ held out).
- Secondary: BLIND rerun on 1,000 held-out arena games with each net: share of blind picks, and the blind gain to the end.
- Tertiary: Foul Play at 200k iterations, raw, 500 pairs per arm (time allowing).

**Rule:** PASS if the primary lower bound is above 0 and the estimate at least +1 point; then the search with the `rare` net is tested (FPMIX-style against Foul Play, then the arena).
Futility: primary upper bound below +1. Collapse stop: entropy below 0.50 or ptop above 0.60 for 5 monitored updates in a row (G9q's guards). Anything else: OPEN.

**Known limits** (Codex R63): roots come only from games that reach the drawn turn (long games weigh more); the Rust simulator does not carry the count of fainted teammates (Supreme Overlord, Last Respects, Revival Blessing: label noise in those positions).

**What it cannot show:** the labels come from S against S; a move that only beats S's own replies would be learnt as good (exploitation of the self-play opponent). The outside opponents and Foul Play decide.
