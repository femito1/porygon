# ROBUST screen — stop

**Exploratory.** The weakest penalty won on the first half and lost on the untouched half. No fresh confirmation. One run of `python -m scripts.netv2_robust.screen THIRD_DIR` on a local copy of THIRD's `third-20261220/full`, under [SCREEN.md](SCREEN.md) fixed in `36a84d7`.

All counts, scores, intervals and percentages below are measured or calculated from measurements (M). Penalties, split and thresholds are design choices (E). The THIRD settings are cited (C).

## One searched decision per game

D is the observable contribution in win percentage points against THIRD's judge, relative to zero penalty. Intervals group games by seed. A change with unknown endings contributes zero to D. The last column allows those changes to go entirely either way.

| Seeds | Penalty | D and 95% interval | Covered decisions | Covered changes | Covered mean | Possible full mean |
|---|---:|---:|---:|---:|---:|---:|
| 5001–5100 | ⅛ | +0.02377 [−0.02120, +0.06875] | 10,459/10,509 | 241/291 | +0.02389 | −0.45201 to +0.49955 |
| 5001–5100 | ¼ | −0.03253 [−0.09794, +0.03288] | 10,414/10,509 | 436/531 | −0.03283 | −0.93652 to +0.87146 |
| 5001–5100 | ½ | −0.14473 [−0.22272, −0.06674] | 10,329/10,509 | 708/888 | −0.14726 | −1.85755 to +1.56808 |
| **5101–5200** | **⅛** | **−0.06071 [−0.11166, −0.00975]** | **10,455/10,501** | **246/292** | **−0.06098** | **−0.49876 to +0.37735** |

First half eligible 10,509/10,596 with 87 voids. Second half eligible 10,501/10,604 (99.03%) with 103 voids. No game errors or missing means. The held-out penalty changed 2.78% of picks. Coverage was 99.56% overall and 84.25% of changes. Both coverage gates passed. D missed +0.05 and the one-sided 90% lower bound was −0.09384 (SE 0.02568), below zero.

## What could overturn this reading?

The missing 46 changes are selected by which moves THIRD's arms chose. If they include good raw favourites that every arm rejected, their outcomes could reverse the sign. They would need to gain about 13.9 points on average to cancel the measured loss. The interval covers only the observable contribution.

Zero disagreed with recorded M2 on 827/10,509 (7.87%) then 838/10,501 (7.98%). The saved averages use up to twice M2's worlds per opponent and are rounded (C, `../netv2_third/measure.py:22–36,68–85`). The penalty could behave differently with the live budget. The judge is related to P4 and subsequent moves use raw networks (C, `../netv2_third/PREREG.md:35`). This screen gives no estimate of a whole-game arena loss.
