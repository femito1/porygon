# R74: forced tries of dismissed moves, learned without the factor pi(a) (2026-12-18 20:40-20:55Z). Codex's attack, my check of each claim, and the decision rule

**The idea.** PPO's expected gradient on a logit carries the factor pi(a), so moves under 1% are almost never revised. Force a uniformly drawn rare move in about 3% of the self-play decisions and learn from its one-sample GAE advantage by a logit update without that factor (NeuRD-like). At 1,200 decisions/s that is 3.11M tries a day, before losses, against 217,531 eight-pair labels in all.

**Offline test.** `scripts/netv2_rare/roots.py --pick uniform --trails` (seeds 401-404, start net S, `council/rare-20261218/trails`) writes the critic's view after every turn of 8 paired continuations from the true battle; `onetry.py` compares one critic-scored try with the results of other worlds. The generator with trails repeated 12 of 12 earlier labels (seed 101) exactly.

## Decision rule, written at 20:50Z before any number of onetry.py on real data was read

Read at lambda 0.754, "rare move against v(root)"; intervals = bootstrap over games. The learning curve (curve.py, last block) had shown its points at 1/16 (1.7%) and the first draw at 1/8 (2.2%) when this was written, and 6.3% with all games was known.

| | one try | learning curve |
|---|---|---|
| **Go on** (design a fork) | upper bound of "tries worth one label" at most 14 (= at least one present label set a day) and lower bound of the correlation of true means at least 0.75 | from 1/2 to all games: at least +2 points of explained variance |
| **Drop** | lower bound of the tries above 14, or upper bound of the correlation below 0.60 | or: last doubling under +1 point |
| **Otherwise** | more roots before deciding | |

"Go on" is not a fork. A fork also needs a replay on held-out games, judged by independent worlds, of at least +1 point per 100 games at a label budget that can be collected: the only tail that pays is the top one, and it is empty today (the network's top 5% is truly +0.006 +- 0.005).

## Codex's claims

| Claim | My check | Holds? |
|---|---|---|
| The tries-per-label formula ignores systematic error; corrected, 59 tries instead of 9 at r2 0.05, correlation 0.6 | His formula is right for ONE position tried again and again. Self-play gives a NEW position each time, where an error that cannot be predicted from the position acts as noise. Simulated (40 features, 15% explained, 60 repeats): equal fit error between 6 and 7 tries per label; 59 tries give a ninth of the error. The right number is the ratio of the r2 (6.5) | **no for our use**; mine was also off (9.2). Both are printed now. His thresholds for r2 (0.08) rest on his formula and are not taken over |
| One b, fixed for all 8 worlds, is not the policy mixture that v(root) stands for | roots.py draws one b per root. The spread of b enters the "truth" and no try can predict it | yes: the correlation printed is a lower bound if the critic is calibrated |
| Forced replacements are decisions of their own in training, turns in the trail | deep.py appends only at joint requests of a new turn; fastenv_v2.py closes a transition at every next decision of the side | yes. His example (0.185 apart) is extreme by choice; lambdas 0.5 to 1 are printed and bracket it. Needed exactly only if the idea goes on |
| onetry.py does not drop refused first choices or repeated games, nor checks that draws were uniform | true of the version of a19ea3db | **yes, fixed** (same rule as rare.py), tested on made-up rows with both faults |
| The error bar of the top 5% ignores the selection | true | **yes, fixed**: every world chooses in turn, bootstrap over games |
| The warm-up of 100 steps is 5 epochs at 1/16 of the games and 0.64 at 1/2 | learn.py `min(1, (s + 1) / 100)`, batch 512, 10,139 rows = 19.8 steps an epoch | yes; the low end of the curve may be too low. The rule uses only the last doubling |
| A forced move must be cut out of the ordinary stream: no carry into it, no ordinary policy or value loss on it, for both players | train.py computes adv and ret over whole segments | yes, kept for a design |
| The restoring term needs a fixed reference net; renewing it at every rollout lets shifts add up | rare.py restores the shift from d0 of S | yes, kept for a design |
| Ranking: leave the moves to search first, gate the search second, look-ahead as input third, this idea fourth | His first choice (spend worlds in stages) can make the search faster, hardly stronger: the best other rule on the same scores gives +0.05 hundredths (RARE-LABELS.md) and the noise of one mean is 0.014 against a spread of 0.068 | partly: good for speed. Strength has to come from truer playouts |
| Keep the running RARE fork to its registered end | costs the A40 until 12-20 07:30Z, gives a registered answer for kappa = 2 | yes, kept unless something better is ready for that card |

## Result, 2026-12-18 21:20Z, read by the rule above

3,095 positions (4 left out: unfinished or refused; no duplicate). Lambda 0.754, rare move against v(root):

| | value | go on needs | drop needs |
|---|---|---|---|
| tries worth one label | 2.10 [1.64, 2.56] | upper bound at most 14: **yes** | lower bound above 14: no |
| correlation of true means | 0.603 [0.553, 0.660] | lower bound at least 0.75: **no** | upper bound below 0.60: no |
| last doubling of the learning curve | +1.8 points | at least +2: **no** | under +1: no |

**By the rule: undecided; more roots before deciding.** Decided afterwards, not registered: no more roots are bought. The interval would close around 0.60 and cannot reasonably reach 0.75, so "go on" is out of reach and only "drop" or "undecided" are left. The idea is parked, not refuted.

What speaks for it: one critic-scored try of a new position is worth half an eight-pair label (r2 0.21 against 0.45), so tries in self-play would be cheap. What speaks against it: the 5% of positions where one try looks best for the rare move are truly worth -0.012 [-0.040, +0.019] (measured against one try of b): no gain to be found at the top, as with the labels and the network.
The true lesson of the critic is its bias, not its noise: at lambda 0.754 its systematic error is as large as what it sees (correlation 0.60). Generator and analysis: `raretrails` (stopped after this), `onetry.py` sha 3e2a9004.
