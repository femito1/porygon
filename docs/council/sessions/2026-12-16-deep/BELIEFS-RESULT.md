# BELIEFS step 1: can our network use better knowledge of the opponent's sets? OPEN

2026-12-16. Rule: `scripts/netv2_beliefs/PREREG.md`. Cluster: `council/beliefs-20261216`. 2,473 decisions of 1,000 stored games, all reached on the pilot's path. The network, not retrained, was told the
real sets of the opposing Pokemon already seen. Points per 100 games over the network as it is, first order, 95% over games:

| measure | estimate |
|---|---|
| registered: told the real sets | +2.10 [-0.10, +4.40] |
| clean decisions only, the others counted as 0 | +1.14 [-0.73, +3.10] |
| clean decisions only, scaled to all | +1.89 [-1.21, +5.15] |
| only where at most 5% of its choices fall outside the stored menu | +1.84 [-0.29, +4.09] |
| the best move by the stored true values (hindsight, best of noisy values: not reachable) | +62.03 [+56.06, +68.07] |

Verdict by the rule: **OPEN** (estimate above +1.5, lower bound not above 0). Step 2 may be run once as a cheap test; nothing is trained on this ground.

- The policy moved by 18.4%; the critic's squared error against the true value fell from 0.0369 to 0.0351.
- Not clean: 39.9% of the decisions, nearly all because an item was used up, removed or swapped (976), where the told network was certain of an item that is gone. Found by Codex (`audits/R52-beliefs-training.md`)
  after the first result was known; the three clean or menu rows are therefore post hoc.
- The first scoring divided by zero where the told network left the stored menu; such moves now count for nothing. 2.55% of its choices are of this kind. Codex: if those moves could be worth anything from
  a loss to a win, the bounds are about 42 points wide. The estimate rests on their being about average.
- It says nothing about a network *trained* with such knowledge, nor about the unseen part of the team.

## Step 2: sharper chances for the hidden moves, from the opponent's orders so far. OPEN, narrowly; nothing follows from it

Scored 2026-12-17, 40 of 40 shards, all 2,473 decisions of 1,000 games. Rule: step 2 of `PREREG.md`. Points per 100 games over the network as it is, 95% over games; the last column is the range if moves without a
stored value were lost or won.

| arm | estimate | policy moved | range |
|---|---|---|---|
| `told`: weighed by the opponent's orders | +0.24 [-0.74, +1.25] | 4.2% | -1.71 to +2.14 |
| `shuffled`: the same weights on random teams | +0.27 [-0.53, +1.10] | 2.6% | -1.26 to +2.10 |
| `real`: the true moves (cheats) | +0.17 [-1.59, +1.95] | 11.4% | -8.28 to +9.76 |
| `told` - `shuffled` | -0.04 [-1.10, +1.06] | 4.3% | -1.56 to +1.15 |
| `told`, without decisions after an item swap (1.0% of them) | +0.24 [-0.74, +1.25] | 4.1% | -1.70 to +2.14 |

By the rule: not a pass (it needed +1 with a lower bound above 0, and more than `shuffled`), and not closed (the upper bound, 1.25, is above +1). So **OPEN**, no match and no training on this ground. The estimate is no better than
that of random weights, and even the true moves show no gain, with a wide interval. This concerns the network as trained; whether the *search* gains from the same weights is the INFORMED match, still running.

## Starting training games from human positions: parked, not refuted

Codex proposed it (`audits/R52-beliefs-training.md`), a test of whether our mistakes are larger in such positions was drafted, and Codex then advised dropping it (`audits/R53-starts.md`). Checked afterwards, its reasons are weaker than its verdict:
- too few positions: the arithmetic is right (+-0.66 against a target of 0.94), and solved by about 3,000 a side;
- hindsight from the true battle: true, but it is in both groups, so it does not by itself spoil their difference;
- matching on the critic's value can remove the positions of interest: right, and solved by matching on turn and Pokemon left only;
- neither answer settles whether such training helps from turn one: right, as for any cheap test before training. It could only be a veto.
It is parked because the bot hardly needs positions that its own play does not reach unless the skill carries over, which nothing shows yet. It may be taken up again.

## Do the arena's levels and moves agree with our sets file? Nearly

`scripts/netv2_bench/season.js` on 1,850 recorded arena games against the sets file of our checkout (2026-11-09): 132 of 21,055 Pokemon (0.6%) have another level, always by one (Mudsdale, Iron Thorns, Rotom-Mow,
Avalugg); 170 of 41,298 moves used (0.4%) are outside our pool, many of them called or copied moves (Ditto, Medicham). It compares the last switch-in of each
name and the moves used with the species' whole move pool: it cannot show whether set combinations, frequencies, items or abilities agree.
