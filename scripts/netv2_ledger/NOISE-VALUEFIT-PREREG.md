# Two checks on "playouts inside training" (registered 2026-12-15, before any game; user request)

Network: live G9q 4.970B (sha256 8e110c66…), the network of HONEST, DISTILL and WORLDS. Both checks run after WORLDS finishes, on the
G9 training allocation's spare CPUs, so that they slow nothing that is running.

## 1. NOISE: were the distillation labels mostly noise?

The held-out label shard of DISTILL (labels7.npz, seed 8266417, 100 raw self-play games) is labelled again by `labels.py --salt 1`.
The games and roots are the same, but the worlds, replies, battle dice and continuations are all redrawn. `noise_check.py` matches the roots
(game, turn, menu, prior rounded to 1e-3) and reports the correlation of the two runs' move advantages (Q minus the menu mean): the
split-half reliability of a 16-world label. It also reports, at β 0.02 and 0.05, how far the two runs' targets are apart compared with how far a target moves from the prior,
plus argmax agreement.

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

**Test.** Identical honest search (16 worlds, current honest.py) with each network, against the raw network, 16 shards × 40 pairs,
seeds **8266800 + k**: ORIG, FITS, FITR on the same 640 pairs. Contrasts, paired by (shard, pair): FITS − ORIG and FITS − FITR.

**Rule (look 1, two-sided 95% = one-sided 97.5%).** ADOPT if both contrasts are at least +1.5 points and both lower bounds are above 0.
SHELVE playouts-inside-training if both upper bounds are below +1.5. OPEN otherwise. A second look at 5,600 pairs per arm would run only if
OPEN, under the same rule, and is not started by this registration. Forecasts: Codex +1 (R9); Claude +0.5.
