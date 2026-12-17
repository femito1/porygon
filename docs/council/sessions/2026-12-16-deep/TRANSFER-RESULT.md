# TRANSFER: late self-play still helps against outsiders, by less than against ourselves (2026-12-17). Registered verdict: OPEN

Rule: `scripts/netv2_transfer/PREREG.md`. Cluster: `council/transfer-20261216`. Nine cells of 12,288 mirrored pairs against outsiders and four mirror cells of 6,144 (half in each seat order), 135,168 pairs in all; raw networks, temperature 0.5.

| G9q cooled at | P4 (human clone) | G9s (from scratch) | G9P4 (sister run) | its older self |
|---|---|---|---|---|
| 0.605 billion | 71.72% | 69.23% | 45.17% | |
| 2.035 billion | 74.18% | 72.13% | 50.65% | 55.95% [55.38, 56.52] over 0.605 |
| 4.960 billion | 75.13% | 73.97% | 53.18% | 53.22% [52.65, 53.80] over 2.035 |

Elo gained, 95% over pairs; D = gain against the opponent minus half the mirror gain:

| | early (0.6 to 2.0) | D early | late (2.0 to 5.0) | D late |
|---|---|---|---|---|
| mirror | 41.5 [37.5, 45.6] | | 22.4 [18.4, 26.4] | |
| P4 | 21.7 [15.1, 28.1] | +0.9 [-6.0, +7.8] | 8.7 [2.2, 15.2] | -2.5 [-9.3, +4.3] |
| G9s | 24.3 [18.2, 30.5] | +3.6 [-2.8, +10.0] | 16.2 [9.9, 22.6] | +5.0 [-1.6, +11.6] |
| G9P4 | 38.1 [32.5, 43.7] | +17.4 [+11.5, +23.2] | 17.6 [12.2, 23.2] | +6.5 [+0.7, +12.3] |

**By the rule: OPEN.** P4 and G9s count only if their early D is above 0 for certain; neither is. No training fork is started on this ground.

Read after the fact, not registered:
- Late training improved G9q against all three (all three lower ends above 0). "It only learns to beat itself" is not supported.
- Against P4 and G9s it gains about half of the mirror gain, early and late alike (0.52 and 0.59 early, 0.39 and 0.72 late): a steady discount, no sign of a break.
- What did change is the pace: 41.5 Elo in 1.43 billion decisions, then 22.4 in 2.93 billion, 3.8 times slower per decision.
- The design was too strict: the half was a guess, and it turned out to be the actual value, so the check could hardly pass.
