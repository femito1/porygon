# STYLE: an opponent has a style and it shows within a game, but it explains too little (2026-12-17): KILL for the search

Rule: `scripts/netv2_styles/PREREG.md`. Cluster: `council/style-20261217`. Fit: 1,487 arena games, always without the scored opponent's family. Scored once: 586 later games, 15,970 orders. Relative gain in log loss of
the opponent's next order over the present model (mean of our network and the human clone):

| | all | awsome | chimera | missingnozero |
|---|---|---|---|---|
| games | 586 | 89 | 249 | 248 |
| one common tilt, fixed | +0.79% [0.55, 1.05] | +0.28% | +0.95% | +0.86% |
| **styles, learnt in the game** | **+1.45% [1.09, 1.83]** | +0.76% | +1.51% | +1.68% |
| of which the learning | +0.76% [0.47, 1.08] | +0.58% | +0.67% | +0.91% |
| learnt against fixed | +0.67% [0.40, 0.95] | +0.48% | +0.57% | +0.83% |

The search bar was +2% with a lower bound above +1%; the upper bound is below +2%: **KILL**. The effect is there (every family gains, the old games split in half gave the same: +1.41%), it is only small.

- In every fit the others switch more than our model says (but less into unseen Pokemon), play a little sharper and protect more. They differ from each other most in Tera and healing.
- So what surprises us in real opponents is mostly not a lasting taste of the kinds listed here. Copies of our network with such tilts would be a poor stand-in for real opponents; varied training opponents would have to come from
  networks that were trained differently.
- Limits: three families of bots; 15 hand-made features; about 20% of the requests show no order.
