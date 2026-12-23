# RARE with the search: result (scored once, 2026-12-23)

**OPEN on both questions. The live network stays.** With the search, the network trained with lessons is not shown to be better than the blind one or than the live one. All 12,000 pairs complete, no shard failed.

| arm | mean, 95% | against P3 | against J |
|---|---|---|---|
| rare | 57.01 ± 1.00 | 61.30 | 52.73 |
| blind | 56.90 ± 1.00 | 60.60 | 53.20 |
| live | 56.55 ± 1.00 | 60.65 | 52.45 |

| question | paired difference, 97.5% | verdict |
|---|---|---|
| rare - blind | **+0.11 [-1.43, +1.66]** | OPEN (upper end is not below +1) |
| rare - live | **+0.46 [-1.08, +2.01]** | OPEN |

By opponent (95%): rare - blind +0.70 ± 1.88 (P3), -0.47 ± 1.94 (J); rare - live +0.65 ± 1.91 (P3), +0.27 ± 1.91 (J).

## Reading
- The raw gain was +2.0 against P4, in two training runs. Against blind, a gain that large with the search lies outside the interval; a gain of about 1 does not.
- On its own this does not say that the search removes the gain: the +2 was measured against another opponent (P4). The registered raw diagnostic (now read, below) (the same three networks without search against P3 and J, 20,000 pairs each) decides between "the search already finds what the lessons teach" and "the gain was mostly against P4".
- By the rule (Neither): no Foul Play check, no arena trial, no cooled version of `rare`.

## Raw diagnostic (read once, 2026-12-23 18:30Z; registered, no rule)
The same three networks without search, 20,000 pairs against each opponent, no void game (95%).

| arm | against P3 | against J |
|---|---|---|
| rare | 75.21 ± 0.40 | 53.72 ± 0.45 |
| blind | 73.12 ± 0.41 | 51.73 ± 0.45 |
| live | 75.36 ± 0.40 | 53.06 ± 0.45 |

| paired difference | raw | P3 | J | with the search (above, as 95%) |
|---|---|---|---|---|
| rare - blind | **+2.04 ± 0.42** | +2.08 ± 0.57 | +1.99 ± 0.63 | +0.11 ± 1.35 |
| rare - live | +0.25 ± 0.42 | -0.15 ± 0.56 | +0.66 ± 0.63 | +0.46 ± 1.35 |

- **The raw gain was not specific to P4.** It is +2 against P3 and against J as well.
- **Most of it is missing when both sides search.** Raw minus searched gain: +1.93 ± 1.41 (95%, computed afterwards, the two tests taken as independent). That fits "the search already finds what the lessons teach". It is not proof of that cause: the opponents search too in one test and not in the other, and a searched gain of about 1 remains possible.
- **`rare` is about level with the live network even raw** (+0.25 ± 0.42). The live network was cooled down after training and `rare` was not, so this says nothing about a cooled `rare`.
- One `rare` and one blind network were used; two blind networks differ by chance too (sd 0.47 raw).
