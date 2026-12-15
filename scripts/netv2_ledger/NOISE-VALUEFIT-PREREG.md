# Two checks on "playouts inside training" (registered 2026-12-15, before any game; user request)

Network: live G9q 4.970B (sha256 8e110c66…), the network of HONEST, DISTILL and WORLDS. Both checks run after WORLDS finishes, on the
G9 training allocation's spare CPUs, so that they slow nothing that is running.

## 1. NOISE: were the distillation labels mostly noise?

The games of DISTILL's held-out label shard (seed 8266417, 100 raw self-play games) are labelled twice with the current code:
`labels.py --salt 0` and `--salt 1`. The games and roots are the same, and the worlds, replies, battle dice and continuations are independent. Both runs use the
same code, so a sampler change since DISTILL cannot pass for noise (Codex R11). The current sampler is the one DISTILL used, plus the R10/R11 fixes. `noise_check.py` matches roots by (game, turn, seat), requires identical
encoded observations and the same menu (others are counted as diverged and left out), and aligns moves by action id. It reports the
correlation of the two runs' move advantages (Q minus the menu mean): the split-half reliability of a 16-world label. A 95% interval comes from resampling games.
It also reports, at β 0.02 and 0.05, how far the two runs' targets are apart compared with how far a target moves from the prior, plus argmax
agreement. Correlation is the verdict; target distances are read alongside it. It is VOID if fewer than 80% of roots match or the correlation is
undefined. What it measures is the reliability of 16-world labels under the current sampler, on the roots both runs kept. DISTILL's labels came from
the same sampler before the R10/R11 fixes (dropped undrawable worlds and rejected forks, legality after the draw), so the verdict on DISTILL is by
that close analogy, not a re-measurement of its exact labels.

Rule, on the advantage correlation r:
- **NOISE-DOMINATED** if r < 0.5. DISTILL did not test the idea fairly: its labels were mostly noise. The next fair test would use labels
  with reliability at least 0.8. By Spearman-Brown that needs k × 16 worlds, with k = 4(1 − r)/r (reported).
- **RELIABLE** if r ≥ 0.8. The labels carried the search's choices, and the network could not learn them from 35k roots: DISTILL stands as a fair negative.
- **MIXED** otherwise.
Claude's forecast, written before any data: r ≈ 0.55 (mixed). A 2-game smoke test with 4 worlds then gave r = 0.60 at 4 worlds, which
Spearman-Brown projects to about 0.86 at 16, so the forecast was revised to r ≈ 0.8 after the smoke. The thresholds were written before it. If fewer than
80% of roots match, the check is void.

## 2. VALUEFIT: Codex R9 B / R10 design, look 1

**Data.** `honest.py --dump` on seeds 8266900 + k (k = 0…7), 50 pairs each (400 pairs, 800 games): the focal side plays HONEST search
(16 worlds) against the raw network, and every joint-decision observation of the focal side is saved with the game's final score. Same seeds
with `--no-search`: raw against raw on the same teams. Pairs 0–39 of each shard train, pairs 40–49 are held out (320 / 80).

**Fit.** `value_fit.py`: only the value head, on frozen trunk features, binary cross-entropy to the final score, Adam 1e-4, up to 30
epochs, best held-out epoch kept, every other weight asserted unchanged (so policy, opponent head and the raw opponent are identical). FITS
comes from the search games, FITR from the raw games. Held-out log loss of the original head and of each fit is reported on both held-out sets.

**Code fixes before launch (Codex R11).** Each fork's legality (traps, disabled moves) is recomputed after the hidden team is drawn, and a fork whose
focal action is rejected gives no value. A candidate missing any world is not scored, as for undrawable worlds. So ORIG is not bitwise the BASE
arm of WORLDS. Held-out log loss of each fit is also reported on the other set's held-out pairs.

**Test.** Identical honest search (16 worlds, current honest.py) with each network, against the raw network, 16 shards × 40 pairs,
seeds **8266800 + k**: ORIG, FITS, FITR on the same 640 pairs. Contrasts, paired by (shard, pair): FITS − ORIG and FITS − FITR.

**Rule (look 1, two-sided 95% = one-sided 97.5%).** ADOPT if both contrasts are at least +1.5 points and both lower bounds are above 0.
SHELVE playouts-inside-training if both upper bounds are below +1.5. OPEN otherwise. A second look at 5,600 pairs per arm would run only if
OPEN, under the same rule, and is not started by this registration. **Completeness:** every worker's exit status is checked, and every shard must carry
its seed and an end record. A pair counts only with one game per seat (`check_complete.py`). If any arm has fewer than 98% of its pairs complete, no
verdict is given. Paired contrasts and each arm's score use only pairs with exactly one game per seat (compare.py), complete in both arms. Reported alongside: the share
of decisions with a menu (at least two candidates) in which some candidate went unscored (`partial` over `menued`, e.g. a switch rejected as trapped in some world). Forecasts: Codex +1 (R9); Claude +0.5.
