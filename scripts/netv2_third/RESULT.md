# THIRD: result

Scored once, 2026-12-20 14:38Z, with all 200 seeds (rule: `PREREG.md`, fixed before the run). **Verdict: OPEN.**

M3 (our network, P4 and G9s simulated) minus M2 (the live bot: our network and P4), equal computing, against a network neither of them simulates:
**+0.056 [-0.017, +0.129]** points per 100 games, for one searched decision.
GOOD needed the lower end above 0, NO needed the upper end below +0.10. Neither holds.

Fit: 21,200 searched decisions, 190 void (0.90%, limit 5%), no game errors. If every lost decision had gone fully one way: -0.840 to +0.952, so the lost ones could in theory decide it.

Reported without a verdict (95% intervals, one look at each, not corrected for their number):

| | differ in | against the judge | against ourselves |
|---|---|---|---|
| M3 minus M2 | 10.0% | +0.056 [-0.017, +0.129] | -0.072 [-0.170, +0.025] |
| M2 minus S | 13.1% | -0.020 [-0.102, +0.062] | -0.117 [-0.224, -0.010] |
| SG minus M2 | 13.6% | +0.011 [-0.071, +0.093] | -0.019 [-0.131, +0.093] |
| PG minus M2 | 14.2% | -0.052 [-0.141, +0.038] | -0.271 [-0.389, -0.153] |
| all minus M3 (three times the computing) | 8.7% | +0.028 [-0.036, +0.092] | +0.034 [-0.053, +0.121] |
| M3 minus S | 15.6% | +0.037 [-0.054, +0.128] | -0.189 [-0.310, -0.067] |

**What it says.**
- A third opponent is not shown to help. What that means for whole games is not known: adding the upper end up over some 20 searched decisions gives about 2.6 points a game, but that gains add up is an assumption.
- The exploratory +0.19 and +0.18 of equal-01 did not show up at that size here. That was another comparison (mix against our network alone, other positions, 8 worlds); the nearest one here, M2 minus S, gives -0.020 [-0.102, +0.062].
- So against this judge the second opponent of the live bot is not shown to help either. This does not touch the live setting: it was chosen on other evidence, and this judge is kin of P4 and of one kind only.

**What follows, by the rule.** OPEN says nothing either way. The live search keeps its two opponents, and no whole games of M3 are played. **Training against several opponents was not tested here**: this measured only which opponents the search imagines. The result is no argument for such training and no argument against it. No extra seeds are added to this run: that would be a second look.

**Limits.** As in `PREREG.md`: raw networks play on after the picked move, one judge, and the judge is kin of P4.

**Checked by Codex (@Inui) the same day:** rebuilt on its own from the 200 files, same numbers; with the uncertainty grouped by seed [-0.014, +0.127], still OPEN. One deviation from the rule found: the search code drops a decision when fewer than half of all 192 worlds work, before the arms are looked at. The rule named only too few worlds in M2 or M3. All 190 void decisions fell at that gate; the saved data do not show how many M2 and M3 would have kept. They would have to average -6.2 points to cancel the mean.
