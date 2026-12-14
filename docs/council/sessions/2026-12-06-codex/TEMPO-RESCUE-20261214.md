# Preventing an early knockout with priority or defensive Tera

The reply-filtered rule reduced direct knockouts before the selected
move could be attempted by **2.53 percentage points**, with a 95%
interval of **+1.60 to +3.45**. It raised terminal score by **+0.17 points**
[−0.11, +0.46] and changed losses before turn 25 by **+0.07 points**
[−0.23, +0.37]. Its terminal score interval excludes the registered
minimum +0.50 point gain. The verdict is **stop**.

| Rule | Roots selected | Terminal score gain | Root knockout reduction |
|---|---:|---:|---:|
| Reply-filtered | 39, including 28 Tera | +0.17 [−0.11, +0.46] | +2.53 [+1.60, +3.45] |
| Maximum-threat screen alone | 86, including 70 Tera | −0.09 [−0.58, +0.41] | +2.80 [+1.83, +3.76] |

Effects are across all 1,024 originals with zero differences where
the rule would keep the sampled move. We audited 1,376 terminal
continuations and both forced orders and simulator seeds for every
branch. Against the frozen 605M opponent, the reply-filtered branches
produced 219 root knockouts under the sampled action and 12 under the
alternative. Terminal wins increased from 121 to 135 in these paired
branches, and losses before turn 25 increased from 97 to 103.

The descriptive breakdown has 88 draws per arm for ordinary moves
and 224 for Tera. Ordinary alternatives changed root knockouts from
32 to zero and losses before 25 from 46 to 34. Tera alternatives changed
root knockouts from 187 to 12 while losses before 25 went from 51 to 69.
The two groups contain different positions. This breakdown motivates
separate estimates of the value of preserving Tera, without establishing
that spending Tera caused the difference between groups.

[Protocol](../../../../scripts/netv2_early_turn/TEMPO-RESCUE-PREREG.md)
· [Evidence](evidence/tempo-rescue/)
