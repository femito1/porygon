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
- This does not yet say that the search removes the gain: the +2 was measured against another opponent (P4). The registered raw diagnostic (the same three networks without search against P3 and J, 20,000 pairs each) decides between "the search already finds what the lessons teach" and "the gain was mostly against P4".
- By the rule (Neither): no Foul Play check, no arena trial, no cooled version of `rare`.
