# Distilling honest one-turn search into the raw network: result (DISTILL-PREREG.md)

Labels: 800 raw self-play games of the live G9q network (4.970B), 40,353 searched joint decisions (35,387 train, 4,966 held out = labels7).
Fine-tune 4 epochs, Adam 2e-5. Each arm is tested against the original raw network, 1,000 seat-swapped pairs:

| arm | target moved (TV from prior) | held-out CE to its target, before → best → final | h2h vs original |
|---|---|---|---|
| primary β 0.02 | 0.159 | 0.8254 → 0.8222 → 0.8272 | **50.10 [48.33, 51.87]** |
| soft β 0.05 | 0.080 | 0.7755 → 0.7755 → 0.7778 | 50.30 [48.68, 51.92] |
| control β 1e9 | 0.000 | 0.7895 → 0.7895 → 0.7921 | 50.90 [49.47, 52.33] |

**Verdict: OPEN by the registered rule** (primary below 52, upper bound 51.87 is not below 51), and in practice null. Its point estimate is under
the control's. The control is inside [48, 52], so the pipeline itself is neutral.

What it says: the search's choices did not generalise. On held-out roots the network got 0.4% closer to the search's targets after one
epoch, then drifted away. The search is worth 13 points when it runs, but 35k one-shot labels of a 16-world Q estimate taught the network nothing it could
carry to new states. Either the per-root target is mostly noise at β 0.02 (16 worlds; the Q gaps it reacts to are a few hundredths), or
the gain lives in exact per-state arithmetic (damage rolls, speed order, KO thresholds) that a policy prior cannot learn from this many examples.
Both readings point the same way: **keep search at play time**. Putting search in the training loop is not supported at this scale.

## Addendum, 2026-12-15

NOISE (OVERNIGHT-RESULT.md): 16-world labels have reliability 0.885, so "mostly noise" above is ruled out as the explanation. The search's gain is about +9, not 13.
