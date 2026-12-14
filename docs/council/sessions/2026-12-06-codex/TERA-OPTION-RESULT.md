# Having Tera is worth a lot; spending it to stop a knockout shows no net gain

768 fresh games gave 36 positions where the chosen attack was at high risk of
a knockout first and Terastallizing with the same attack removed most of that
risk. Each position was played out eight times per arm (864 continuations).

| Arm | Score from these 36 positions | Root knockouts in 288 |
|---|---:|---:|
| Attack now, Tera still available later | 52.1% | 154 |
| Same attack with Tera now | 51.4% | 16 |
| Same attack, Tera never available | 37.2% | 154 |

| Effect over all 768 games | Points | 95% interval |
|---|---:|---:|
| Keeping Tera for later, against never having it | +0.70 | +0.30 to +1.10 |
| Using Tera now, against never having it | +0.67 | +0.12 to +1.21 |
| Using Tera now, against keeping it | −0.03 | −0.40 to +0.34 |
| Root knockouts prevented | +2.25 | +1.26 to +3.23 |
| Early losses prevented | 0.00 | −0.32 to +0.32 |

This is consistent with the earlier rescue result: using Tera now prevents
the knockout, and any net effect lies between −0.40 and +0.34 points here.
The scores come from 288 continuations per arm. The intervals use all 768
games. Both component gains have positive lower bounds, which is the
registered condition for testing a policy that weighs one against the other.

**That follow-up has low priority.** The positions are rare (36 in 768 games),
and replacing the network's choice by "always Tera now" is bounded at +0.34
points. A policy that picked the better arm position by position could gain
more, but eight draws per position are too few to tell real differences
between positions from noise. The policy here is the frozen cooled 2.035B
G9q and the opponent is the weaker cooled 605M network.

The first attempt failed on a missing module before playing any game. The
seed was unused when this run started.

[Protocol](../../../../scripts/netv2_early_turn/TERA-OPTION-PREREG.md) · [Evidence](evidence/tera-option)
